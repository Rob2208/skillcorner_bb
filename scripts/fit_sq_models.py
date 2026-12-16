"""
Optional: fit our own shot quality models and compare them with SkillCorner's.

Not needed to reproduce the main analysis (which uses SkillCorner's shot quality). It shows
how all available data, including tracking, can be turned into an expected-value model
with out-of-sample predictions for every shot (leave-one-game-out cross-fitting with nested
tuning), and it produces the predictions for the robustness check in shot_making_analysis.py.

Expected result: with ~1,300 shots our models are well calibrated but discriminate worse
than SkillCorner's model (log-loss ~0.636-0.645 vs 0.614; AUC ~0.65 vs 0.71). Raw tracking
features add little beyond SkillCorner's tracking-derived event features at this sample size.
Runtime with tuning: ~5-10 minutes on 2 cores.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from skillcorner_bb import plots
from skillcorner_bb import skillcorner as skc
from skillcorner_bb import sqmodel as sm


def find_project_root(start: Path = Path.cwd()) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("pyproject.toml not found above the working directory")


ROOT = find_project_root()
DATA_ROOT = ROOT / "competition"
OUT = ROOT / "outputs" / "sq_models"
OUT.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT / "outputs" / "cache"

USE_TRACKING = True            # tracking probably necessary when more data available, this project: small data set -> small/no effect
LEARNERS = ["xgb", "gam"]
FEATURE_SETS = ["location", "small","extensive"]       # to be faster: remove "extensive" from the list
TUNE = True                                # nested tuning (False: default hyperparameters, fast)
N_JOBS = 2
SEED = 0

# ---------------------------------------------------------------------------- data
shots = skc.build_shot_table(DATA_ROOT, tracking=USE_TRACKING, cache_dir=CACHE_DIR)["shots"]
fsets = skc.feature_sets(USE_TRACKING)

# ---------------------------------------------------------------------------- fit
preds = {"skillcorner": shots["sq_skillcorner"].to_numpy(), "base_rate": sm.crossfit_base_rate(shots)}
logs = {}
for ln in LEARNERS:
    for fn in FEATURE_SETS:
        learner = sm.make_learner(ln) if ln == "gam" else sm.make_learner(ln, seed=SEED)
        key = f"{ln}_{fn}"
        print(f"fitting {key} ...")
        preds[key], logs[key] = sm.crossfit_predict(shots, fsets[fn], learner, tune=TUNE, n_jobs=N_JOBS)

# ---------------------------------------------------------------------------- evaluate
y = shots["made"].to_numpy()
metrics = sm.evaluate_all(y, preds).sort_values("log_loss")
print(metrics.round(4).to_string())
comparison = pd.DataFrame([{"model": k, **sm.paired_bootstrap(y, v, preds["skillcorner"], "log_loss",
                                                               groups=None, seed=SEED)}
                           for k, v in preds.items() if k not in ("skillcorner", "base_rate")])
print("Log-loss difference to SkillCorner (negative = better):\n", comparison.round(4).to_string(index=False))

fig = plots.plot_calibration_curves(
    y, {k: v for k, v in preds.items() if k != "base_rate" and (k == "skillcorner" or k.endswith("_small"))},
    reference="skillcorner", title="Our shot quality models vs SkillCorner's (out of sample)")
plots.save_figure(fig, OUT / "calibration_curves.png")
plt.show()

# ---------------------------------------------------------------------------- save
metrics.to_csv(OUT / "metrics.csv")
comparison.to_csv(OUT / "comparison_to_skillcorner.csv", index=False)
pd.concat(logs, names=["model", "fold"]).to_csv(OUT / "tuning_log.csv")
out = shots[["id", "gameId", "shooterId", "made"]].copy()
for k, v in preds.items():
    if k not in ("skillcorner", "base_rate"):
        out[f"sq_{k}"] = v
out.to_csv(OUT / "sq_predictions.csv", index=False)
print("written to", OUT)
