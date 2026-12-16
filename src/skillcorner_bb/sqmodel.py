"""
Expected-value (shot quality / xG) models with cross-fitting.

Sport-agnostic: everything works on a table with one row per attempt, a 0/1 outcome,
feature columns and a grouping column for the folds (e.g. games). The main entry point
is :func:`crossfit_predict`, which returns out-of-sample probabilities for every attempt,
the input that the inference module needs.

Learners (both heavily regularised for small data):
  * GAMLearner: logistic GAM (pyGAM), penalised splines + ridge-penalised linear terms
  * XGBLearner: gradient boosted trees (xgboost), shallow trees, strong L2 penalty
Tuning is nested inside the cross-fitting (inner leave-one-group-out), so no held-out
group ever influences its own predictions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FeatureSet:
    """
    A named set of feature columns.

    Parameters
    ----------
    name : str
        Label used in outputs.
    numeric : list of str
        Numeric columns (splines in the GAM if they have enough distinct values).
    categorical : list of str, optional
        Categorical columns (one-hot encoded; rare levels dropped).
    """
    name: str
    numeric: list[str]
    categorical: list[str] = field(default_factory=list)

    def columns(self) -> list[str]:
        """All columns of the set."""
        return self.numeric + self.categorical


# --------------------------------------------------------------------------
# Design matrix (fitted on training data only -> no leakage into held-out games)
# --------------------------------------------------------------------------
class Design:
    """
    Turns a DataFrame into a numeric matrix.
    mode='gam': median imputation + missing indicators, one-hot categoricals.
    mode='xgb': NaN kept (xgboost handles it), one-hot categoricals.
    Term types: 'spline' for numeric columns with >= `min_unique` distinct values,
    otherwise 'linear'.
    """

    def __init__(self, fs: FeatureSet, mode: str = "gam", min_unique: int = 10, min_level_count: int = 15,
                 winsor: float = 0.01):
        self.fs, self.mode, self.min_unique, self.min_level_count = fs, mode, min_unique, min_level_count
        self.winsor = winsor

    def fit(self, df: pd.DataFrame) -> "Design":
        num_all = df[self.fs.numeric].astype(float)
        # drop columns that are constant (or entirely missing) in the training data
        self.numeric = [c for c in self.fs.numeric if num_all[c].nunique(dropna=True) > 1]
        num = num_all[self.numeric]
        self.medians = num.median()
        # winsorise at training quantiles: splines must not extrapolate and a few
        # extreme tracking values should not drive the fit (gam mode only)
        self.mins, self.maxs = num.quantile(self.winsor), num.quantile(1 - self.winsor)
        wins = num.fillna(self.medians).clip(lower=self.mins, upper=self.maxs, axis=1)
        self.means, self.sds = wins.mean(), wins.std().replace(0, 1.0)
        self.na_cols = [c for c in self.numeric if num[c].isna().any()] if self.mode == "gam" else []
        self.levels = {}
        for c in self.fs.categorical:
            vc = df[c].astype(str).value_counts()
            keep = list(vc[vc >= self.min_level_count].index)
            self.levels[c] = keep[1:] if len(keep) > 1 else []       # first kept level = reference
        self.names, self.types = [], []
        for c in self.numeric:
            self.names.append(c)
            n_unique = num[c].clip(lower=self.mins[c], upper=self.maxs[c]).nunique()
            self.types.append("spline" if n_unique >= self.min_unique else "linear")
        for c in self.na_cols:
            self.names.append(f"{c}__missing")
            self.types.append("linear")
        for c, lv in self.levels.items():
            for level in lv:
                self.names.append(f"{c}=={level}")
                self.types.append("linear")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.numeric].astype(float)
        cols = []
        if self.mode == "gam":
            # impute with training medians, winsorise to the training quantile range,
            # standardise with training moments (numerical stability)
            num = num.fillna(self.medians).clip(lower=self.mins, upper=self.maxs, axis=1)
            cols.append(((num - self.means) / self.sds).to_numpy())
            for c in self.na_cols:
                cols.append(num[[c]].isna().astype(float).to_numpy())
        else:
            cols.append(num.to_numpy())
        for c, lv in self.levels.items():
            v = df[c].astype(str).to_numpy()
            for level in lv:
                cols.append((v == level).astype(float)[:, None])
        return np.hstack(cols)


def _logloss(y, p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _inner_folds(groups: np.ndarray):
    for g in np.unique(groups):
        yield g, groups != g, groups == g


# --------------------------------------------------------------------------
# Learners
# --------------------------------------------------------------------------
class GAMLearner:
    """
    Logistic GAM (pyGAM). Every numeric term is a penalised spline with a small
    basis; binary / dummy columns are ridge-penalised linear terms. One shared
    smoothing parameter `lam` (same value for all terms) is chosen by nested
    leave-one-game-out CV on log-loss. Large lam = heavy regularisation.
    Splines carry two penalties: the usual second-derivative (wiggliness) penalty
    with weight lam and a ridge penalty with weight lam * ridge_ratio, which also
    shrinks the (otherwise unpenalised) linear part of each spline.
    """
    name = "gam"

    def __init__(self, n_splines: int = 6, lam_grid=(1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0), ridge_ratio: float = 0.1,
                 max_iter: int = 200):
        self.n_splines, self.lam_grid, self.max_iter = n_splines, tuple(lam_grid), max_iter
        self.ridge_ratio = ridge_ratio

    def default_params(self):
        return {"lam": 100.0}

    def _fit(self, X, y, types, lam):
        from pygam import LogisticGAM, l, s
        terms = None
        for j, t in enumerate(types):
            if t == "spline":   # wiggliness penalty + ridge penalty (also shrinks the linear part)
                term = s(j, n_splines=self.n_splines, lam=[lam, lam * self.ridge_ratio],
                         penalties=["derivative", "l2"])
            else:               # ridge-penalised linear term (pyGAM's default leaves it unpenalised)
                term = l(j, lam=lam * self.ridge_ratio, penalties="l2")
            terms = term if terms is None else terms + term
        gam = LogisticGAM(terms, max_iter=self.max_iter)
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
            warnings.simplefilter("ignore")
            gam.fit(X, y)
        return gam

    def tune(self, df, y, groups, fs):
        scores = {}
        for lam in self.lam_grid:
            tot, n = 0.0, 0
            try:
                for _, tr, va in _inner_folds(groups):
                    des = Design(fs, "gam").fit(df[tr])
                    gam = self._fit(des.transform(df[tr]), y[tr], des.types, lam)
                    p = self._predict(gam, des.transform(df[va]))
                    tot += _logloss(y[va], p) * va.sum()
                    n += va.sum()
                scores[lam] = tot / n
            except Exception as e:                               # numerical failure -> skip value
                warnings.warn(f"GAM lam={lam} failed: {e}")
                scores[lam] = np.inf
        best = min(scores, key=scores.get)
        return {"lam": best, "inner_logloss": scores[best], "grid": scores}

    def fit_predict(self, df_tr, y_tr, df_te, fs, params):
        des = Design(fs, "gam").fit(df_tr)
        gam = self._fit(des.transform(df_tr), y_tr, des.types, params["lam"])
        return self._predict(gam, des.transform(df_te))

    @staticmethod
    def _predict(gam, X):
        # pyGAM computes exp(eta) / (1 + exp(eta)); for very large eta this is inf/inf = NaN, true value 1
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
            warnings.simplefilter("ignore")
            return np.clip(np.nan_to_num(gam.predict_proba(X), nan=1.0), 1e-6, 1 - 1e-6)  # NaN = inf/inf -> p = 1


class XGBLearner:
    """
    Gradient boosted trees (xgboost) with heavy regularisation: shallow trees,
    large min_child_weight, strong L2 penalty, row/column subsampling, small
    learning rate. Depth / min_child_weight and the number of boosting rounds are
    chosen by nested leave-one-game-out CV on log-loss (averaged learning curves).
    """
    name = "xgb"

    def __init__(self, grid=None, base_params=None, max_rounds: int = 800, monotone: dict | None = None,
                 seed: int = 0):
        self.grid = grid or [{"max_depth": d, "min_child_weight": m} for d in (1, 2, 3) for m in (10, 30)]
        self.base = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.03,
                     "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 10.0, "reg_alpha": 0.0,
                     "tree_method": "hist", "nthread": 1, "seed": seed, "verbosity": 0}
        if base_params:
            self.base.update(base_params)
        self.max_rounds, self.monotone = max_rounds, monotone

    def default_params(self):
        return {"max_depth": 2, "min_child_weight": 20, "n_rounds": 300}

    def _params(self, des, extra):
        p = {**self.base, **{k: v for k, v in extra.items() if k not in ("n_rounds", "inner_logloss")}}
        if self.monotone:
            p["monotone_constraints"] = "(" + ",".join(str(self.monotone.get(n, 0)) for n in des.names) + ")"
        return p

    def tune(self, df, y, groups, fs):
        import xgboost as xgb
        best = None
        for g in self.grid:
            curve, n = np.zeros(self.max_rounds), 0
            for _, tr, va in _inner_folds(groups):
                des = Design(fs, "xgb").fit(df[tr])
                dtr = xgb.DMatrix(des.transform(df[tr]), label=y[tr])
                dva = xgb.DMatrix(des.transform(df[va]), label=y[va])
                res = {}
                xgb.train(self._params(des, g), dtr, num_boost_round=self.max_rounds,
                          evals=[(dva, "va")], evals_result=res, verbose_eval=False)
                curve += np.asarray(res["va"]["logloss"]) * va.sum()
                n += va.sum()
            curve /= n
            k = int(np.argmin(curve))
            if best is None or curve[k] < best["inner_logloss"]:
                best = {**g, "n_rounds": k + 1, "inner_logloss": float(curve[k])}
        return best

    def fit_predict(self, df_tr, y_tr, df_te, fs, params):
        import xgboost as xgb
        des = Design(fs, "xgb").fit(df_tr)
        bst = xgb.train(self._params(des, params), xgb.DMatrix(des.transform(df_tr), label=y_tr),
                        num_boost_round=int(params["n_rounds"]))
        return bst.predict(xgb.DMatrix(des.transform(df_te)))


def make_learner(name: str, **kw):
    return {"gam": GAMLearner, "xgb": XGBLearner}[name](**kw)


# --------------------------------------------------------------------------
# Cross-fitting
# --------------------------------------------------------------------------
def _one_fold(df, y, groups, g, fs, learner, tune):
    tr, te = groups != g, groups == g
    params = learner.tune(df[tr], y[tr], groups[tr], fs) if tune else learner.default_params()
    pred = learner.fit_predict(df[tr], y[tr], df[te], fs, params)
    return g, np.where(te)[0], pred, params


def crossfit_predict(df: pd.DataFrame, fs: FeatureSet, learner, outcome: str = "made",
                     group_col: str = "gameId", tune: bool = True, n_jobs: int = 1):
    """
    Out-of-sample predictions for every row by leave-one-group-out cross-fitting.

    For every group g (e.g. a game), the model, including its tuning (an inner
    leave-one-group-out loop on the remaining groups), sees only the other groups and
    predicts the rows of g. Every attempt therefore gets an out-of-sample expected value,
    which is what the inference functions require.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per attempt with the outcome, the feature columns of ``fs`` and ``group_col``.
    fs : FeatureSet
        Features to use.
    learner : GAMLearner or XGBLearner
        See :func:`make_learner`.
    outcome : str, default "made"
        0/1 outcome column.
    group_col : str, default "gameId"
        Column defining the cross-fitting folds (whole groups are held out).
    tune : bool, default True
        Nested tuning; False uses the learner's default hyperparameters (much faster).
    n_jobs : int, default 1
        Parallel outer folds.

    Returns
    -------
    pred : numpy.ndarray
        Out-of-sample probabilities aligned with ``df`` (positional).
    log : pandas.DataFrame
        Tuned hyperparameters per held-out group.
    """
    df = df.reset_index(drop=True) if not df.index.equals(pd.RangeIndex(len(df))) else df
    y = df[outcome].to_numpy().astype(int)
    groups = df[group_col].to_numpy()
    games = np.unique(groups)
    if n_jobs == 1:
        res = [_one_fold(df, y, groups, g, fs, learner, tune) for g in games]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(df, y, groups, g, fs, learner, tune) for g in games)
    pred = np.full(len(df), np.nan)
    log = []
    for g, idx, p, params in res:
        pred[idx] = p
        log.append({"game": g, **{k: v for k, v in params.items() if k != "grid"}})
    return pred, pd.DataFrame(log)


def crossfit_base_rate(df: pd.DataFrame, outcome: str = "made", group_col: str = "gameId") -> np.ndarray:
    """Null model for comparisons: the training-fold mean outcome (leave-one-group-out)."""
    pred = np.empty(len(df))
    for g in df[group_col].unique():
        te = (df[group_col] == g).to_numpy()
        pred[te] = df.loc[~te, outcome].mean()
    return pred


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def calibration_fit(y, p, eps=1e-6, max_iter=50, tol=1e-10):
    """
    Logistic recalibration y ~ a + b * logit(p), unpenalised, fitted by Newton-Raphson.
    Ideal calibration: a = 0, b = 1. No sklearn dependency (avoids its penalty API changes).
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    X = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    beta = np.array([0.0, 1.0])                       # start at perfect calibration
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
        w = mu * (1 - mu)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * w[:, None])
        step = np.linalg.solve(hess + 1e-10 * np.eye(2), grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return float(beta[0]), float(beta[1])


def expected_calibration_error(y, p, n_bins=10):
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float(np.sum(d["n"] * np.abs(d["y"] - d["p"])) / d["n"].sum())


def evaluate(y, p) -> dict:
    """
    Probability-forecast metrics: log-loss, Brier, AUC, mean prediction minus mean
    outcome, calibration intercept/slope (ideal 0/1) and expected calibration error.
    """
    from sklearn.metrics import roc_auc_score
    a, b = calibration_fit(y, p)
    return {"log_loss": _logloss(y, p), "brier": float(np.mean((p - y) ** 2)),
            "auc": float(roc_auc_score(y, p)), "mean_pred_minus_fg": float(np.mean(p) - np.mean(y)),
            "cal_intercept": a, "cal_slope": b, "ece": expected_calibration_error(y, p)}


def evaluate_all(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """:func:`evaluate` for several models: ``preds`` maps model name -> predictions."""
    return pd.DataFrame({k: evaluate(y, v) for k, v in preds.items()}).T


def evaluate_by_group(df, preds: dict[str, np.ndarray], group_col="gameId", outcome="made") -> pd.DataFrame:
    """Log-loss and Brier score per group (e.g. per held-out game) for several models."""
    rows = []
    for g, idx in df.groupby(group_col).indices.items():
        y = df[outcome].to_numpy()[idx]
        for k, v in preds.items():
            rows.append({group_col: g, "model": k, "n": len(idx), "log_loss": _logloss(y, v[idx]),
                         "brier": float(np.mean((v[idx] - y) ** 2))})
    return pd.DataFrame(rows)


def paired_bootstrap(y, p_a, p_b, metric: str = "log_loss", groups=None, n_boot: int = 2000, seed: int = 0):
    """
    Bootstrap of metric(a) - metric(b) (negative = a better for log loss/Brier).
    groups=None resamples shots; otherwise whole groups (e.g. games) are resampled.
    """
    rng = np.random.default_rng(seed)
    if metric == "log_loss":
        la = -(y * np.log(np.clip(p_a, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p_a, 1e-6, 1)))
        lb = -(y * np.log(np.clip(p_b, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p_b, 1e-6, 1)))
    elif metric == "brier":
        la, lb = (p_a - y) ** 2, (p_b - y) ** 2
    else:
        raise ValueError(metric)
    diff = la - lb
    if groups is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boots = diff[idx].mean(axis=1)
    else:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        sums = np.array([diff[groups == g].sum() for g in ug])
        cnts = np.array([(groups == g).sum() for g in ug])
        pick = rng.integers(0, len(ug), size=(n_boot, len(ug)))
        boots = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return {"diff": float(diff.mean()), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "share_boot_a_better": float((boots < 0).mean())}


def reliability_table(y, p, n_bins=10) -> pd.DataFrame:
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b").agg(
        mean_pred=("p", "mean"), fg=("y", "mean"), n=("y", "size"))
    d["se"] = np.sqrt(d["fg"] * (1 - d["fg"]) / d["n"])
    return d.reset_index(drop=True)
