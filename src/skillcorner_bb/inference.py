"""
Uncertainty quantification for "actual minus expected" metrics.

Sport-agnostic. Input is a table with one row per attempt (shot) and columns for

  outcome   0/1 result (made, goal, completion, ...)
  expected  out-of-sample probability of a 1 from any model (shot quality, xG, ...).
            It must not have been fitted on the attempt it predicts (cross-fitted, or an
            external model such as SkillCorner's shot quality).
  group     unit of interest (player, team, ...)
  period    only for change tests (e.g. game, month, season)
  features  only for method="residualized": the context variables Z of the attempts

Two quantities per group:

  expected rate   mean expected value of the group's attempts: how good the attempts are
                  ("shot quality", "shot diet")             -> expected_rate(), expected_rate_change()
  over expected   actual minus expected: what the group makes of its attempts
                  ("shot making", "finishing")              -> over_expected(), over_expected_change()

Inference methods for "over expected" (p-values and confidence intervals):

  "naive"         Normal approximation with the Bernoulli variance implied by the expected
                  values, sqrt(sum h(1 - h)). Fast and transparent. Ignores the estimation
                  error of the expected-value model, which matters only for large samples.
  "bootstrap"     Parametric bootstrap: outcomes are re-simulated from the expected values.
                  p-values from simulations under the null, intervals from simulations at the
                  group's own observed level (percentile intervals). No normal approximation,
                  so better for small samples; intervals can be asymmetric. Breaks down at the
                  boundary (a group with 0% or 100% success), which is flagged.
  "residualized"  Residualised statistic (generalised covariance measure; Bajons & Kook,
                  2025, "rGAX/rqSI"): sum (Y - h)(X - f), where f = P(X = 1 | Z) is a
                  cross-fitted propensity model. Valid with machine-learning expected values
                  as long as h and f are jointly good enough (double robustness). Its
                  advantage over "naive" appears with large samples; with few attempts per
                  group f is hard to learn and the result is close to a league-centred naive
                  estimate. Compares the group with the rest of the league by construction.

Output tables have one row per group with n, estimate, ci_low, ci_high, p_value (and
p_adj if a multiple-testing correction is requested). By default estimates are per
attempt in percentage points (scale="per_unit", percent=True); scale="total" gives sums
(e.g. "+4 makes over expected"). detail=True adds the ingredients (actual, expected, se,
test statistic, propensity diagnostics).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = ["calibration", "expected_rate", "expected_rate_change", "over_expected",
           "over_expected_change", "adjust_pvalues", "crossfit_propensity", "shift_to_mean"]

_BASE_COLS = ["group", "method", "n", "estimate", "ci_low", "ci_high", "p_value"]
_BASE_COLS_CHANGE = ["group", "method", "n_a", "n_b", "estimate", "ci_low", "ci_high", "p_value"]


# ==========================================================================
# Small helpers
# ==========================================================================
def _zcrit(level: float) -> float:
    return float(stats.norm.ppf(0.5 + level / 2))


def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def shift_to_mean(p: np.ndarray, target: float) -> np.ndarray:
    """
    Shift probabilities on the logit scale so that their mean equals ``target``.

    Keeps the ranking of the attempts; corresponds to a logistic model with a group-specific
    intercept, ``logit P(Y = 1) = logit p + a``.

    Parameters
    ----------
    p : array of float
        Probabilities.
    target : float
        Desired mean, strictly between 0 and 1.

    Returns
    -------
    numpy.ndarray
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p))
    a = optimize.brentq(lambda a: np.mean(_expit(lg + a)) - target, -20, 20)
    return _expit(lg + a)


def _target_mean(y: np.ndarray) -> tuple[float, bool]:
    """Observed mean, moved half an attempt away from 0/1 (boundary flag returned)."""
    n = len(y)
    m = y.mean()
    lo, hi = 0.5 / n, 1 - 0.5 / n
    return float(np.clip(m, lo, hi)), bool(m <= 0 or m >= 1)


def adjust_pvalues(p, how: str = "holm") -> np.ndarray:
    """
    Multiple-testing adjustment.

    Parameters
    ----------
    p : array-like of float
        Raw p-values (NaN allowed, passed through).
    how : {"holm", "bonferroni", "bh"}, default "holm"
        Holm and Bonferroni control the family-wise error rate; "bh" (Benjamini-Hochberg)
        controls the false discovery rate.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the original order.
    """
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    if how == "bonferroni":
        adj = np.minimum(1.0, q * m)
    elif how == "holm":
        order = np.argsort(q)
        adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * q[i]))
            adj[i] = run
    elif how == "bh":
        order = np.argsort(q)[::-1]
        adj = np.empty(m)
        run = 1.0
        for k, i in enumerate(order):
            rank = m - k
            run = min(run, q[i] * m / rank)
            adj[i] = min(run, 1.0)
    else:
        raise ValueError(f"unknown adjustment {how!r}")
    out[ok] = adj
    return out


def _simulate(p_list: list[np.ndarray], fns: list, n_boot: int, seed: int, chunk: int = 2000):
    """Statistics fns[k](Y*) with Y* ~ Bernoulli(p_list[k]); the same uniforms for all k."""
    rng = np.random.default_rng(seed)
    n = len(p_list[0])
    out = [[] for _ in fns]
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        U = rng.random((b, n))
        for k, (p, fn) in enumerate(zip(p_list, fns)):
            out[k].append(fn((U < p).astype(float)))
        done += b
    return [np.concatenate(o) for o in out]


def _sim_pvalue(obs: float, sims: np.ndarray) -> float:
    """Two-sided simulation p-value: smaller tail doubled, with +1 correction."""
    lo = (np.sum(sims <= obs) + 1) / (len(sims) + 1)
    hi = (np.sum(sims >= obs) + 1) / (len(sims) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def _select_groups(df, group, groups, min_n, mask=None):
    counts = (df[mask] if mask is not None else df)[group].value_counts()
    cand = counts.index.tolist() if groups is None else [g for g in groups if g in counts.index]
    return [g for g in cand if counts[g] >= min_n]


def _finish(rows: list[dict], base: list[str], detail: bool, adjust: str | None) -> pd.DataFrame:
    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab
    if adjust:
        tab["p_adj"] = np.nan
        for m in tab["method"].unique():
            sel = tab["method"] == m
            tab.loc[sel, "p_adj"] = adjust_pvalues(tab.loc[sel, "p_value"], adjust)
        base = base + ["p_adj"]
    cols = base + [c for c in tab.columns if c not in base] if detail else base
    return tab[cols].reset_index(drop=True)


# ==========================================================================
# Propensity model f(Z) = P(X = 1 | Z)
# ==========================================================================
class _FeaturePrep:
    """
    Minimal, generic preprocessing for the propensity model (fitted on training rows only):
    numeric columns -> median imputation (+ missing indicator), winsorising at the 1%/99%
    quantiles, standardising; other columns -> dummies for levels with >= min_count rows.
    """

    def __init__(self, min_count: int = 5):
        self.min_count = min_count

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "_FeaturePrep":
        d = df[cols]
        self.num = [c for c in cols if pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c])]
        self.cat = [c for c in cols if c not in self.num]
        num = d[self.num].astype(float)
        self.num = [c for c in self.num if num[c].nunique(dropna=True) > 1]
        num = num[self.num]
        self.med = num.median()
        self.lo, self.hi = num.quantile(0.01), num.quantile(0.99)
        w = num.fillna(self.med).clip(self.lo, self.hi, axis=1)
        self.mu, self.sd = w.mean(), w.std().replace(0, 1.0)
        self.na = [c for c in self.num if num[c].isna().any()]
        self.levels = {}
        for c in self.cat:
            vc = d[c].astype(str).value_counts()
            keep = vc[vc >= self.min_count].index.tolist()
            self.levels[c] = keep[1:]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.num].astype(float)
        parts = [((num.fillna(self.med).clip(self.lo, self.hi, axis=1) - self.mu) / self.sd).to_numpy()]
        for c in self.na:
            parts.append(num[[c]].isna().to_numpy(float))
        for c, lv in self.levels.items():
            v = df[c].astype(str).to_numpy()
            parts += [(v == x).astype(float)[:, None] for x in lv]
        X = np.hstack(parts) if parts else np.zeros((len(df), 0))
        return X


def _ridge_logistic(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 100, tol: float = 1e-8):
    """Ridge logistic regression (intercept unpenalised) by Newton-Raphson."""
    Xa = np.column_stack([np.ones(len(X)), X])
    pen = np.full(Xa.shape[1], lam)
    pen[0] = 0.0
    beta = np.zeros(Xa.shape[1])
    ybar = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    beta[0] = np.log(ybar / (1 - ybar))
    for _ in range(max_iter):
        mu = _expit(Xa @ beta)
        grad = Xa.T @ (y - mu) - pen * beta
        hess = Xa.T @ (Xa * (mu * (1 - mu))[:, None]) + np.diag(pen) + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


_XGB_DEFAULTS = {"max_depth": 2, "eta": 0.05, "min_child_weight": 5, "subsample": 0.8,
                 "colsample_bytree": 0.8, "reg_lambda": 10.0, "n_rounds": 300,
                 "early_stopping_rounds": 30}


def _fit_predict_propensity(Xtr, xtr, Xte, propensity, params, seed):
    params = dict(params or {})
    if propensity == "constant":
        return np.full(len(Xte), xtr.mean())
    if propensity == "ridge":
        beta = _ridge_logistic(Xtr, xtr, lam=params.get("lam", 10.0))
        return _expit(beta[0] + Xte @ beta[1:])
    if propensity == "xgboost":
        import xgboost as xgb
        p = {**_XGB_DEFAULTS, **params}
        n_rounds, esr = p.pop("n_rounds"), p.pop("early_stopping_rounds")
        p.update({"objective": "binary:logistic", "eval_metric": "logloss", "seed": seed,
                  "nthread": p.get("nthread", 1), "verbosity": 0})
        rng = np.random.default_rng(seed)
        val = rng.random(len(xtr)) < 0.2
        if xtr[val].sum() >= 5 and xtr[~val].sum() >= 5:          # enough positives for early stopping
            bst = xgb.train(p, xgb.DMatrix(Xtr[~val], label=xtr[~val]), num_boost_round=n_rounds * 5,
                            evals=[(xgb.DMatrix(Xtr[val], label=xtr[val]), "va")],
                            early_stopping_rounds=esr, verbose_eval=False)
            return bst.predict(xgb.DMatrix(Xte), iteration_range=(0, bst.best_iteration + 1))
        bst = xgb.train(p, xgb.DMatrix(Xtr, label=xtr), num_boost_round=n_rounds)
        return bst.predict(xgb.DMatrix(Xte))
    if hasattr(propensity, "fit") and hasattr(propensity, "predict_proba"):
        try:
            from sklearn.base import clone
            est = clone(propensity)
        except Exception:                                          # not an sklearn estimator
            import copy
            est = copy.deepcopy(propensity)
        est.fit(Xtr, xtr)
        return est.predict_proba(Xte)[:, 1]
    raise ValueError("propensity must be 'ridge', 'xgboost', 'constant' or an estimator with fit/predict_proba")


def crossfit_propensity(df: pd.DataFrame, x, features: list[str], propensity="ridge",
                        propensity_params: dict | None = None, n_folds: int = 5, folds=None,
                        stratify: bool = True, seed: int = 0) -> np.ndarray:
    """
    Cross-fitted propensity f(Z) = P(X = 1 | Z) for every row.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows (attempts) with the feature columns.
    x : array-like of {0, 1}
        Indicator of interest (e.g. 1 = attempt by this player / in period B).
    features : list of str
        Columns Z. Numeric columns are imputed, winsorised and standardised; other columns
        become dummies. Preprocessing is fitted on the training folds only.
    propensity : {"ridge", "xgboost", "constant"} or estimator, default "ridge"
        Model for f. "ridge": ridge logistic regression; "xgboost": shallow boosted trees
        (needs a reasonable number of positives); "constant": the training share of X = 1
        (no Z); or any estimator with ``fit(X, y)`` and ``predict_proba(X)``.
    propensity_params : dict, optional
        "ridge": {"lam": 10.0}; "xgboost": tree parameters plus "n_rounds" and
        "early_stopping_rounds" (defaults: depth 2, eta 0.05, min_child_weight 5, ...).
    n_folds : int, default 5
        Number of cross-fitting folds (reduced automatically if there are fewer positives).
    folds : str or array-like, optional
        Own fold labels (a column name or an array), e.g. games. Overrides n_folds.
    stratify : bool, default True
        Random folds with the same share of X = 1 in each (ignored if ``folds`` is given).
    seed : int, default 0

    Returns
    -------
    numpy.ndarray
        Out-of-sample f(Z), clipped to [1e-6, 1 - 1e-6].
    """
    x = np.asarray(x).astype(float)
    n_pos, n_neg = int(x.sum()), int(len(x) - x.sum())
    if folds is not None:
        lab = df[folds].to_numpy() if isinstance(folds, str) else np.asarray(folds)
        _, fold_id = np.unique(lab, return_inverse=True)
    else:
        k = int(max(2, min(n_folds, n_pos, n_neg)))
        rng = np.random.default_rng(seed)
        fold_id = np.empty(len(x), dtype=int)
        if stratify:
            for v in (0, 1):
                idx = np.where(x == v)[0]
                rng.shuffle(idx)
                fold_id[idx] = np.arange(len(idx)) % k
        else:
            fold_id = rng.permutation(len(x)) % k
    if propensity in ("ridge", "xgboost") and n_pos < 30:
        warnings.warn(f"Only {n_pos} attempts with X = 1: the propensity model can barely be learned; "
                      "the residualized estimate will be close to a league-centred naive one.", stacklevel=3)
    f = np.empty(len(x))
    for j in np.unique(fold_id):
        tr, te = fold_id != j, fold_id == j
        if propensity == "constant" or not features:
            f[te] = x[tr].mean()
            continue
        prep = _FeaturePrep().fit(df[tr], features)
        f[te] = _fit_predict_propensity(prep.transform(df[tr]), x[tr], prep.transform(df[te]),
                                        propensity, propensity_params, seed + int(j))
    return np.clip(f, 1e-6, 1 - 1e-6)


def _gcm(y, h, x, f):
    """Residualised sum, its standard error, test statistic and per-unit scale."""
    n = len(y)
    r = (y - h) * (x - f)
    s = float(r.sum())
    sd = float(r.std(ddof=1))
    T = float(np.sqrt(n) * r.mean() / sd) if sd > 0 else np.nan
    return {"sum": s, "se": float(np.sqrt(n) * sd), "T": T, "p": float(2 * stats.norm.sf(abs(T))),
            "scale": float(np.sum(x * (1 - f)))}


# ==========================================================================
# Calibration of the expected-value model
# ==========================================================================
def _calibration_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    X = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        mu = _expit(X @ beta)
        step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-10 * np.eye(2), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def calibration(df: pd.DataFrame, outcome: str, expected: str, by: str | None = None,
                level: float = 0.95, percent: bool = True) -> pd.DataFrame:
    """
    Is the expected-value model calibrated for these data?

    Offset test: sum (Y - h) / sqrt(sum h(1 - h)) ~ N(0, 1) if the model is calibrated on
    average; plus logistic recalibration ``logit P(Y=1) = a + b logit h`` (ideal a = 0, b = 1).
    Useful before using an external model (e.g. one trained on other leagues).

    Parameters
    ----------
    df : pandas.DataFrame
    outcome, expected : str
        0/1 outcome and expected-probability columns.
    by : str, optional
        Column to compute the check per group (e.g. per game); overall if None.
    level : float, default 0.95
    percent : bool, default True
        Report rates and the offset in percentage points.

    Returns
    -------
    pandas.DataFrame
        n, actual, expected, offset (actual - expected per attempt) with CI, z, p_value,
        cal_intercept, cal_slope.
    """
    parts = [("all", df)] if by is None else list(df.groupby(by))
    k = 100.0 if percent else 1.0
    zc = _zcrit(level)
    rows = []
    for g, d in parts:
        y, h = d[outcome].to_numpy(float), d[expected].to_numpy(float)
        n = len(y)
        se = np.sqrt(np.sum(h * (1 - h)))
        z = (y - h).sum() / se
        a, b = _calibration_slope(y, h) if n >= 20 else (np.nan, np.nan)
        rows.append({"group": g, "n": n, "actual": k * y.mean(), "expected": k * h.mean(),
                     "offset": k * (y - h).mean(), "ci_low": k * ((y - h).sum() - zc * se) / n,
                     "ci_high": k * ((y - h).sum() + zc * se) / n, "z": z,
                     "p_value": float(2 * stats.norm.sf(abs(z))), "cal_intercept": a, "cal_slope": b})
    return pd.DataFrame(rows)


# ==========================================================================
# Expected rate ("shot quality")
# ==========================================================================
def expected_rate(df: pd.DataFrame, expected: str, group: str, groups=None, min_n: int = 1,
                  level: float = 0.95, percent: bool = True, detail: bool = False,
                  adjust: str | None = None) -> pd.DataFrame:
    """
    Mean expected value of each group's attempts ("shot quality"), with t-intervals.

    The interval treats the group's attempts as a sample of its typical attempts:
    se = sd(h) / sqrt(n). It is conditional on the observed games: attempts within a game
    share context (opponent, line-up), which this interval does not capture, so it is
    optimistic when a group was observed in few games. The p-value tests equality with the
    mean expected value of all attempts.

    Parameters
    ----------
    df : pandas.DataFrame
    expected : str
        Expected-probability column.
    group : str
        Column with the units of interest.
    groups : list, optional
        Subset of groups (default: all).
    min_n : int, default 1
        Minimum number of attempts per group.
    level : float, default 0.95
    percent : bool, default True
        Percentage points.
    detail : bool, default False
        Add sd and se.
    adjust : {"holm", "bonferroni", "bh"}, optional
        Multiple-testing correction (adds p_adj).

    Returns
    -------
    pandas.DataFrame
        group, method, n, estimate, ci_low, ci_high, p_value [, p_adj, sd, se].
    """
    k = 100.0 if percent else 1.0
    league = df[expected].mean()
    rows = []
    for g in _select_groups(df, group, groups, min_n):
        h = df.loc[df[group] == g, expected].to_numpy(float)
        n = len(h)
        sd = h.std(ddof=1) if n > 1 else np.nan
        se = sd / np.sqrt(n)
        tc = stats.t.ppf(0.5 + level / 2, n - 1) if n > 1 else np.nan
        t = (h.mean() - league) / se if se > 0 else np.nan
        rows.append({"group": g, "method": "t", "n": n, "estimate": k * h.mean(),
                     "ci_low": k * (h.mean() - tc * se), "ci_high": k * (h.mean() + tc * se),
                     "p_value": float(2 * stats.t.sf(abs(t), n - 1)) if n > 1 else np.nan,
                     "sd": k * sd, "se": k * se})
    return _finish(rows, _BASE_COLS, detail, adjust)


def expected_rate_change(df: pd.DataFrame, expected: str, group: str, period: str, levels: tuple,
                         groups=None, min_n: int = 1, level: float = 0.95, percent: bool = True,
                         detail: bool = False, adjust: str | None = None) -> pd.DataFrame:
    """
    Change in the mean expected value between two periods (B minus A), Welch t-interval.

    Same caveat as :func:`expected_rate`: conditional on the observed games.

    Parameters
    ----------
    df : pandas.DataFrame
    expected, group, period : str
        Columns.
    levels : tuple (A, B)
        The two values of ``period`` to compare; estimate = B - A.
    groups, min_n, level, percent, detail, adjust
        As in :func:`expected_rate`; ``min_n`` applies to each period.

    Returns
    -------
    pandas.DataFrame
        group, method, n_a, n_b, estimate, ci_low, ci_high, p_value [, p_adj, mean_a, mean_b, se].
    """
    a_lv, b_lv = levels
    k = 100.0 if percent else 1.0
    rows = []
    sub_all = df[df[period].isin([a_lv, b_lv])]
    cand = _select_groups(sub_all, group, groups, 1)
    for g in cand:
        d = sub_all[sub_all[group] == g]
        ha = d.loc[d[period] == a_lv, expected].to_numpy(float)
        hb = d.loc[d[period] == b_lv, expected].to_numpy(float)
        if len(ha) < max(min_n, 2) or len(hb) < max(min_n, 2):
            continue
        va, vb = ha.var(ddof=1) / len(ha), hb.var(ddof=1) / len(hb)
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (len(ha) - 1) + vb ** 2 / (len(hb) - 1)) if se > 0 else np.nan
        diff = hb.mean() - ha.mean()
        tc = stats.t.ppf(0.5 + level / 2, dfw)
        rows.append({"group": g, "method": "welch", "n_a": len(ha), "n_b": len(hb), "estimate": k * diff,
                     "ci_low": k * (diff - tc * se), "ci_high": k * (diff + tc * se),
                     "p_value": float(2 * stats.t.sf(abs(diff / se), dfw)) if se > 0 else np.nan,
                     "mean_a": k * ha.mean(), "mean_b": k * hb.mean(), "se": k * se})
    return _finish(rows, _BASE_COLS_CHANGE, detail, adjust)


# ==========================================================================
# Over expected ("shot making")
# ==========================================================================
def over_expected(df: pd.DataFrame, outcome: str, expected: str, group: str, method: str = "naive",
                  center: str = "model", features: list[str] | None = None, propensity="ridge",
                  propensity_params: dict | None = None, n_folds: int = 5, folds=None,
                  stratify: bool = True, n_boot: int = 5000, seed: int = 0, groups=None,
                  min_n: int = 1, level: float = 0.95, scale: str = "per_unit", percent: bool = True,
                  detail: bool = False, adjust: str | None = None) -> pd.DataFrame:
    """
    Actual minus expected per group, with confidence intervals and p-values.

    The raw quantity is the sum over the group's attempts of (Y - h) (qSI / GAX / "goals
    minus xG"); per attempt it is the success rate minus the mean expected value.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per attempt, all groups (the league), not only the groups of interest.
    outcome, expected, group : str
        0/1 outcome, out-of-sample expected probability, unit of interest.
    method : {"naive", "bootstrap", "residualized"}, default "naive"
        See the module docstring for advantages and limitations.
    center : {"model", "league"}, default "model"
        "model": compare with the expected values as they are (the usual definition).
        "league": subtract the league-wide mean of (Y - h) first, i.e. compare with an
        average group. Matters when the model is offset for these data (see
        :func:`calibration`). "residualized" is league-relative by construction (ignored).
    features : list of str, optional
        Context columns Z for the propensity model (method="residualized" only). Without
        features the propensity is constant.
    propensity, propensity_params, n_folds, folds, stratify
        Propensity model and cross-fitting, see :func:`crossfit_propensity`.
    n_boot : int, default 5000
        Simulations for method="bootstrap".
    seed : int, default 0
    groups : list, optional
        Subset of groups to report (default: all). All rows are still used as the league.
    min_n : int, default 1
        Minimum attempts per reported group.
    level : float, default 0.95
    scale : {"per_unit", "total"}, default "per_unit"
        Per attempt, or summed over the group's attempts (e.g. makes over expected).
    percent : bool, default True
        Per-unit values in percentage points (ignored for scale="total").
    detail : bool, default False
        Add actual, expected, se, statistic, boundary flag and propensity diagnostics.
    adjust : {"holm", "bonferroni", "bh"}, optional
        Multiple-testing correction across groups (adds p_adj).

    Returns
    -------
    pandas.DataFrame
        group, method, n, estimate, ci_low, ci_high, p_value [, p_adj, ...].

    Examples
    --------
    >>> over_expected(shots, "made", "sq", "player", method="naive", min_n=15)
    >>> over_expected(shots, "made", "sq", "team", method="residualized", features=["dist", "contest"])
    """
    if method not in ("naive", "bootstrap", "residualized"):
        raise ValueError("method must be 'naive', 'bootstrap' or 'residualized'")
    if scale not in ("per_unit", "total"):
        raise ValueError("scale must be 'per_unit' or 'total'")
    y = df[outcome].to_numpy(float)
    h = df[expected].to_numpy(float)
    offset = float(np.mean(y - h)) if (center == "league" and method != "residualized") else 0.0
    h_league = shift_to_mean(h, y.mean()) if center == "league" else h
    zc = _zcrit(level)
    alpha = 1 - level
    rows = []
    for k_g, g in enumerate(_select_groups(df, group, groups, min_n)):
        m = (df[group] == g).to_numpy()
        n = int(m.sum())
        ym, hm = y[m], h[m]
        row = {"group": g, "method": method, "n": n, "actual": ym.mean(), "expected": hm.mean()}
        if method == "naive":
            s = float(np.sum(ym - hm) - offset * n)
            se = float(np.sqrt(np.sum(hm * (1 - hm))))
            stat = s / se
            lo, hi = s - zc * se, s + zc * se
            p = float(2 * stats.norm.sf(abs(stat)))
            unit = n
            row.update({"se": se, "statistic": stat})
        elif method == "bootstrap":
            s = float(np.sum(ym - hm) - offset * n)
            target, boundary = _target_mean(ym)
            h_alt = shift_to_mean(hm, target)
            fn = lambda Y, hm=hm, n=n: (Y - hm).sum(axis=1) - offset * n
            null, alt = _simulate([h_league[m], h_alt], [fn, fn], n_boot, seed + k_g)
            p = _sim_pvalue(s, null)
            lo, hi = np.quantile(alt, [alpha / 2, 1 - alpha / 2])
            unit = n
            row.update({"se": float(alt.std()), "boundary": boundary})
        else:
            x = m.astype(float)
            f = crossfit_propensity(df, x, features or [], propensity, propensity_params, n_folds,
                                    folds, stratify, seed + k_g)
            r = _gcm(y, h, x, f)
            s, lo, hi, p = r["sum"], r["sum"] - zc * r["se"], r["sum"] + zc * r["se"], r["p"]
            unit = r["scale"]
            ratio = f[m] / x.mean()
            row.update({"se": r["se"], "statistic": r["T"], "scale": unit,
                        "f_ratio_p10": float(np.quantile(ratio, 0.1)),
                        "f_ratio_p90": float(np.quantile(ratio, 0.9))})
        kk = (100.0 if percent else 1.0) / unit if scale == "per_unit" else 1.0
        row.update({"estimate": kk * s, "ci_low": kk * lo, "ci_high": kk * hi, "p_value": p})
        if scale == "per_unit" and percent:
            row["actual"], row["expected"] = 100 * row["actual"], 100 * row["expected"]
        rows.append(row)
    return _finish(rows, _BASE_COLS, detail, adjust)


def over_expected_change(df: pd.DataFrame, outcome: str, expected: str, group: str, period: str,
                         levels: tuple, method: str = "naive", features: list[str] | None = None,
                         propensity="ridge", propensity_params: dict | None = None, n_folds: int = 5,
                         folds=None, stratify: bool = True, n_boot: int = 5000, seed: int = 0,
                         groups=None, min_n: int = 1, level: float = 0.95, percent: bool = True,
                         detail: bool = False, adjust: str | None = None, keep_draws: bool = False):
    """
    Did a group's actual-minus-expected change between two periods? (B minus A, per attempt)

    Only the group's own attempts in the two periods are used.

    Methods
    -------
    "naive"
        Difference of the per-period means of (Y - h), se = sqrt(se_A^2 + se_B^2) with
        se_k = sqrt(sum_k h(1 - h)) / n_k.
    "bootstrap"
        p-value: outcomes simulated with h shifted to the group's own overall level
        (null: constant actual-minus-expected in both periods, at the group's level).
        Interval: outcomes simulated with h shifted separately to each period's observed
        level; percentile interval. Boundary periods (0% or 100%) are flagged.
    "residualized"
        X = 1{period = B}, f = P(X = 1 | Z) cross-fitted within the group's attempts;
        estimate = sum (Y - h)(X - f) / sum X (1 - f). With a constant f this equals the
        naive difference exactly; a non-constant f additionally adjusts for different
        attempt contexts in the two periods (beyond what h captures).

    Parameters
    ----------
    period : str
        Column defining the periods.
    levels : tuple (A, B)
        Values of ``period`` to compare.
    min_n : int, default 1
        Minimum attempts per period.
    keep_draws : bool, default False
        method="bootstrap" only: also return the simulated null draws per group, for plotting.
    Other parameters
        As in :func:`over_expected`.

    Returns
    -------
    pandas.DataFrame
        group, method, n_a, n_b, estimate, ci_low, ci_high, p_value [, p_adj]. With
        detail=True also the per-period levels (naive) ``level_a``, ``level_a_low``, ...,
        needed by :func:`plots.plot_change`.
    dict, only if keep_draws
        group -> {"null": simulated estimates under H0, "observed": estimate}.
    """
    if method not in ("naive", "bootstrap", "residualized"):
        raise ValueError("method must be 'naive', 'bootstrap' or 'residualized'")
    a_lv, b_lv = levels
    k = 100.0 if percent else 1.0
    zc = _zcrit(level)
    alpha = 1 - level
    sub_all = df[df[period].isin([a_lv, b_lv])]
    rows, draws = [], {}
    for k_g, g in enumerate(_select_groups(sub_all, group, groups, 1)):
        d = sub_all[sub_all[group] == g].reset_index(drop=True)
        y, h = d[outcome].to_numpy(float), d[expected].to_numpy(float)
        b = (d[period] == b_lv).to_numpy()
        a = ~b
        na, nb = int(a.sum()), int(b.sum())
        if na < min_n or nb < min_n or na == 0 or nb == 0:
            continue
        mu_a, mu_b = (y[a] - h[a]).mean(), (y[b] - h[b]).mean()
        se_a = np.sqrt(np.sum(h[a] * (1 - h[a]))) / na
        se_b = np.sqrt(np.sum(h[b] * (1 - h[b]))) / nb
        row = {"group": g, "method": method, "n_a": na, "n_b": nb,
               "level_a": k * mu_a, "level_a_low": k * (mu_a - zc * se_a), "level_a_high": k * (mu_a + zc * se_a),
               "level_b": k * mu_b, "level_b_low": k * (mu_b - zc * se_b), "level_b_high": k * (mu_b + zc * se_b),
               "actual_a": k * y[a].mean(), "actual_b": k * y[b].mean(),
               "expected_a": k * h[a].mean(), "expected_b": k * h[b].mean()}
        diff = mu_b - mu_a
        fn = lambda Y, a=a, b=b, h=h: (Y[:, b] - h[b]).mean(axis=1) - (Y[:, a] - h[a]).mean(axis=1)
        if method == "naive":
            se = np.sqrt(se_a ** 2 + se_b ** 2)
            est, lo, hi = diff, diff - zc * se, diff + zc * se
            p = float(2 * stats.norm.sf(abs(diff / se)))
            row.update({"se": k * se, "statistic": diff / se})
        elif method == "bootstrap":
            target, bnd = _target_mean(y)
            h0 = shift_to_mean(h, target)
            ta, bnd_a = _target_mean(y[a])
            tb, bnd_b = _target_mean(y[b])
            h_alt = h.copy()
            h_alt[a] = shift_to_mean(h[a], ta)
            h_alt[b] = shift_to_mean(h[b], tb)
            null, alt = _simulate([h0, h_alt], [fn, fn], n_boot, seed + k_g)
            est = diff
            p = _sim_pvalue(diff, null)
            lo, hi = np.quantile(alt, [alpha / 2, 1 - alpha / 2])
            row.update({"se": k * float(alt.std()), "boundary": bool(bnd_a or bnd_b)})
            if keep_draws:
                draws[g] = {"null": k * null, "observed": k * diff}
        else:
            x = b.astype(float)
            f = crossfit_propensity(d, x, features or [], propensity, propensity_params,
                                    n_folds, folds, stratify, seed + k_g)
            r = _gcm(y, h, x, f)
            est = r["sum"] / r["scale"]
            lo, hi = (r["sum"] - zc * r["se"]) / r["scale"], (r["sum"] + zc * r["se"]) / r["scale"]
            p = r["p"]
            row.update({"se": k * r["se"] / r["scale"], "statistic": r["T"],
                        "f_min": float(f.min()), "f_max": float(f.max()), "f_const": float(x.mean())})
        row.update({"estimate": k * est, "ci_low": k * lo, "ci_high": k * hi, "p_value": p})
        rows.append(row)
    tab = _finish(rows, _BASE_COLS_CHANGE, detail, adjust)
    return (tab, draws) if keep_draws else tab
