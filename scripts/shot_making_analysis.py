"""
Shot quality vs shot making: how much can we trust "made minus expected"?

Reproduces every table, figure and number of the submission.

  1. Data: shots of the 10 ACB games with SkillCorner's shot quality and our features
  2. Is SkillCorner's shot quality calibrated for this league?
  3. Players: shot quality and shot making, with uncertainty (three methods)
  4. The October / May rematch (Zaragoza vs Breogan): did anyone's shooting change?
  5. Teams
  6. Figures (README and video versions)
  7. Tables and key numbers
  8. Optional robustness check with our own shot quality model (run fit_sq_models.py first)

Expected values: SkillCorner's shot quality (``sq_skillcorner``). Any other out-of-sample
model can be plugged in via EXPECTED. Run top to bottom, or block by block in Positron.
"""

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from skillcorner_bb import inference as inf
from skillcorner_bb import plots
from skillcorner_bb import skillcorner as skc

warnings.filterwarnings("ignore", message="Only .* attempts with X = 1")   # expected for players, see below


# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------
def find_project_root(start: Path = Path.cwd()) -> Path:
    """Walk up from the working directory until pyproject.toml is found."""
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("pyproject.toml not found above the working directory")


ROOT = find_project_root()
DATA_ROOT = ROOT / "competition"                   # SkillCorner opendata-basketball (git submodule)
OUT = ROOT / "outputs"
CACHE_DIR, TABLE_DIR = OUT / "cache", OUT / "tables"
FIG_README, FIG_VIDEO = OUT / "figures" / "readme", OUT / "figures" / "video"
for d in (CACHE_DIR, TABLE_DIR, FIG_README, FIG_VIDEO):
    d.mkdir(parents=True, exist_ok=True)

EXPECTED = "sq_skillcorner"                        # expected-value column used throughout
USE_TRACKING = True                                # tracking features in Z (needs `git lfs pull`), relevant when more data available
Z = skc.feature_sets(USE_TRACKING)["small"].columns()   # context features for "residualized"
PROPENSITY = "ridge"                               # propensity model for "residualized"
METHODS = ["naive", "bootstrap", "residualized"]
ADJUST = "holm"                                    # multiple-testing correction
N_BOOT = 5000
SEED = 0

MIN_SHOTS_PLAYER = 15                              # players in the player analysis
GAME_A, GAME_B = 114234, 191313                    # Zaragoza vs Breogan, 18 Oct 2025 and 29 May 2026
LABEL_A, LABEL_B = "18 Oct 2025", "29 May 2026"
MIN_SHOTS_PER_GAME = 7                             # rematch players: 7+ shots in each game
FOCUS_PLAYER = "Trae Bell-Haynes"                  # largest swing; picked deliberately (see README)
HIGHLIGHT_QUALITY = ["Kassius Robertson", "Pierre Pelos", "Jean Claudio Montero"]

OWN_SQ_FILE = OUT / "sq_models" / "sq_predictions.csv"   # from fit_sq_models.py (optional)
OWN_SQ_COLUMN = "sq_xgb_small"


# --------------------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------------------
data = skc.build_shot_table(DATA_ROOT, tracking=USE_TRACKING, cache_dir=CACHE_DIR)
shots, player_names, team_names = data["shots"], data["players"], data["teams"]
print(data["cleaning_report"].to_string(index=False))
if data["tracking_diagnostics"] is not None:
    print(data["tracking_diagnostics"].round(3).to_string())
print(f"\n{len(shots)} shots, {shots['shooterId'].nunique()} shooters, {shots['gameId'].nunique()} games")
# Expect: 1,313 shots after removing 111 fouled misses, 26 shots without contest level /
# shot quality and 9 heaves; ~190 shooters; 10 games. The first run computes the tracking
# features (several minutes) and caches them in outputs/cache. Tracking diagnostics:
# shooter-vs-event distance ~0 ft, correlation of defender distances ~1.


# --------------------------------------------------------------------------------------
# 2. Is SkillCorner's shot quality calibrated for this league?
# --------------------------------------------------------------------------------------
calib = inf.calibration(shots, "made", EXPECTED)
print(calib.round(3).to_string(index=False))
# Expect: FG% 45.5 vs mean shot quality 44.3, offset +1.2 pp (CI about -1.3 to +3.7, p ~0.36),
# calibration slope ~0.98. No evidence of miscalibration, but the offset means that
# "made minus expected" with SkillCorner's model is ~1 pp positive for an average player.
# Comparisons between methods below therefore use center="league".


# --------------------------------------------------------------------------------------
# 3. Players: shot quality and shot making
# --------------------------------------------------------------------------------------
quality = inf.expected_rate(shots, EXPECTED, "shooterId", min_n=MIN_SHOTS_PLAYER)
making = inf.over_expected(shots, "made", EXPECTED, "shooterId", method="naive", min_n=MIN_SHOTS_PLAYER,
                           adjust=ADJUST)                       # the usual definition (vs the model)
making_methods = pd.concat([
    inf.over_expected(shots, "made", EXPECTED, "shooterId", method=m, center="league", features=Z,
                      propensity=PROPENSITY, n_boot=N_BOOT, seed=SEED, min_n=MIN_SHOTS_PLAYER,
                      adjust=ADJUST, detail=True)
    for m in METHODS], ignore_index=True)

players = quality[["group", "n", "estimate", "ci_low", "ci_high"]].merge(
    making[["group", "estimate", "ci_low", "ci_high", "p_value", "p_adj"]], on="group", suffixes=("_quality", "_making"))
players.insert(0, "player", players["group"].map(player_names))
players["width_ratio"] = ((players["ci_high_making"] - players["ci_low_making"])
                          / (players["ci_high_quality"] - players["ci_low_quality"]))
print(players.drop(columns="group").round(1).sort_values("estimate_making", ascending=False).to_string(index=False))
# Expect: 14 players with 15-28 shots. Shot quality intervals about +-4-14 pp, shot making
# intervals about +-20-25 pp; width ratio 1.5-6, median ~2.9. Robertson: quality 33.6
# (hardest shots), making +26 (CI ~+3 to +50, p ~0.03); Pelos: quality 51 (easiest),
# making -11. After Holm correction no player's shot making differs from expected
# (smallest p_adj ~0.4, Robertson).

print(making_methods.pivot_table(index="group", columns="method", values="estimate")
      .rename(index=player_names).round(1).to_string())
# Expect: the three methods agree within a few pp per player; residualized differs most
# where the propensity f varies (ball-dominant guards). No Holm-significant player.


# --------------------------------------------------------------------------------------
# 4. The rematch: did anyone's shooting change between October and May?
# --------------------------------------------------------------------------------------
change = pd.concat([
    inf.over_expected_change(shots, "made", EXPECTED, "shooterId", "gameId", (GAME_A, GAME_B), method=m,
                             features=Z, propensity=PROPENSITY, n_boot=N_BOOT, seed=SEED,
                             min_n=MIN_SHOTS_PER_GAME, adjust=ADJUST, detail=True)
    for m in ["naive", "residualized"]], ignore_index=True)
change_boot, change_draws = inf.over_expected_change(
    shots, "made", EXPECTED, "shooterId", "gameId", (GAME_A, GAME_B), method="bootstrap", n_boot=N_BOOT,
    seed=SEED, min_n=MIN_SHOTS_PER_GAME, adjust=ADJUST, detail=True, keep_draws=True)
change = pd.concat([change, change_boot], ignore_index=True)
quality_change = inf.expected_rate_change(shots, EXPECTED, "shooterId", "gameId", (GAME_A, GAME_B),
                                          min_n=MIN_SHOTS_PER_GAME, detail=True)
change.insert(1, "player", change["group"].map(player_names))
quality_change.insert(1, "player", quality_change["group"].map(player_names))
print(change[["player", "method", "n_a", "n_b", "level_a", "level_b", "estimate", "ci_low", "ci_high",
              "p_value", "p_adj"]].round(3).to_string(index=False))
print(quality_change[["player", "mean_a", "mean_b", "estimate", "ci_low", "ci_high", "p_value"]].round(1).to_string(index=False))
# Expect: 5 players (Yusta, Bell-Haynes, Robinson, Russell, Alonso). Changes in shot making
# between -17 and +42 pp with intervals of +-35-45 pp.
# Bell-Haynes: -17 pp in October -> +24 pp in May, change +42 pp, naive CI about 0 to +84,
# p ~0.05 (naive), ~0.07 (bootstrap), ~0.03 (residualized; depends on the tracking features
# in Z). Borderline: Holm-adjusted p 0.16-0.34 across 5 players, and he is the largest of 5
# swings by construction. Note: the bootstrap interval (~+2 to +78) can exclude 0 while its
# p-value is 0.07: interval and test come from different simulation models (observed levels
# vs no change), so they need not agree exactly at the margin.
# Shot quality changes: intervals 2.5-4x narrower than for shot making for four of the five
# players; Bell-Haynes is the exception (his shot quality varies unusually much within
# games, sd ~0.25-0.3, so even his shot-quality change is uncertain).


# --------------------------------------------------------------------------------------
# 5. Teams
# --------------------------------------------------------------------------------------
teams = pd.concat([
    inf.over_expected(shots, "made", EXPECTED, "offTeamId", method=m, center="league", features=Z,
                      propensity=PROPENSITY, n_boot=N_BOOT, seed=SEED, adjust=ADJUST)
    for m in METHODS], ignore_index=True)
teams.insert(1, "team", teams["group"].map(team_names))
print(teams.sort_values(["method", "estimate"]).round(3).to_string(index=False))
# Expect: 17 teams with 60-130 shots, intervals about +-10-12 pp (half the player intervals).
# San Pablo Burgos about -13 to -15 pp (p ~0.005-0.02) is the strongest effect, Holm-adjusted
# p ~0.08 with SkillCorner's shot quality: close, but not significant after correction.
# Teams with 60-76 shots played only one game here: a team effect is a team-game effect.


# --------------------------------------------------------------------------------------
# 6. Figures
# --------------------------------------------------------------------------------------
pname = {k: v for k, v in player_names.items()}
short = {k: v.split(" ")[-1] if isinstance(v, str) else str(k) for k, v in player_names.items()}
name_to_id = {v: k for k, v in player_names.items()}
hl_quality = [name_to_id[n] for n in HIGHLIGHT_QUALITY if n in name_to_id]
focus = name_to_id.get(FOCUS_PLAYER)

# README figure 1: shot quality vs shot making (same scale on both axes)
fig = plots.plot_quality_vs_making(
    quality, making, labels=short, highlight=hl_quality,
    title="Shot quality is measured within a few games, shot making is not",
    subtitle="Players with 15+ shots, 95% intervals on the same scale in both directions.\n"
             "Horizontal: mean shot quality of his shots. Vertical: FG% minus shot quality.")
plots.save_figure(fig, FIG_README / "fig1_quality_vs_making.png")
plt.show()

# README figure 2: the rematch, all three methods, plus the shot-quality change
focus_naive = change[(change["group"] == focus) & (change["method"] == "naive")].iloc[0]
fig = plots.plot_change(
    change, quality_change, methods=METHODS, labels=pname, highlight=[focus] if focus else None,
    period_labels=(LABEL_A, LABEL_B),
    title=f"{FOCUS_PLAYER}: {focus_naive['estimate']:+.0f} pp from October to May, "
          f"but the 95% interval runs from {round(focus_naive['ci_low']) + 0:.0f} to {focus_naive['ci_high']:+.0f}",
    subtitle="Zaragoza vs Breogan, same opponent twice. Left: FG% minus shot quality per game. Middle: change "
             "with three methods (p-values right).\nRight: change in shot quality.",
    xlabels={"levels": "FG% minus shot quality (pp)", "change": "Change in shot making (pp)",
             "quality_change": "Change in shot quality (pp)"})
plots.save_figure(fig, FIG_README / "fig2_rematch.png")
plt.show()

# Video versions (1920 x 1080)
for name, fig in {
    "v1_quality_vs_making": plots.plot_quality_vs_making(
        quality, making, labels=short, highlight=hl_quality, preset="video",
        title="Shot quality: precise. Shot making: noisy."),
    "v2_players_forest": plots.plot_forest(
        making_methods, methods=["naive", "residualized"], labels=pname, preset="video",
        title="No player's shot making stands out after 15-28 shots",
        xlabel="FG% minus shot quality (pp), relative to the league, 95% CI"),
    "v3_rematch": plots.plot_change(
        change, quality_change, methods=METHODS, labels=pname, highlight=[focus] if focus else None,
        period_labels=(LABEL_A, LABEL_B), preset="video", title="October vs May: real turnaround or noise?"),
    "v4_null_distribution": plots.plot_null_distribution(
        change_draws[focus]["null"], change_draws[focus]["observed"],
        change_boot.set_index("group").loc[focus, "p_value"], preset="video",
        title=f"{FOCUS_PLAYER}: how often does chance alone produce such a swing?",
        xlabel="Simulated change in shot making if nothing changed (pp)"),
    "v5_teams_forest": plots.plot_forest(
        teams, methods=["naive", "residualized"], labels=team_names, preset="video", show_n=True,
        title="Teams: with 60-130 shots the first real effects appear",
        xlabel="FG% minus shot quality (pp), relative to the league, 95% CI"),
}.items():
    plots.save_figure(fig, FIG_VIDEO / f"{name}.png", preset="video")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 7. Tables and key numbers
# --------------------------------------------------------------------------------------
calib.to_csv(TABLE_DIR / "calibration.csv", index=False)
players.to_csv(TABLE_DIR / "players_quality_vs_making.csv", index=False)
making_methods.assign(player=making_methods["group"].map(player_names)).to_csv(
    TABLE_DIR / "players_making_methods.csv", index=False)
change.to_csv(TABLE_DIR / "rematch_change.csv", index=False)
quality_change.to_csv(TABLE_DIR / "rematch_quality_change.csv", index=False)
teams.to_csv(TABLE_DIR / "teams.csv", index=False)

fc = change[change["group"] == focus].set_index("method")
key = {
    "n_shots": int(len(shots)),
    "calibration_offset_pp": round(float(calib["offset"].iloc[0]), 2),
    "median_width_ratio_making_vs_quality": round(float(players["width_ratio"].median()), 2),
    "players_holm_significant": int((players["p_adj"] < 0.05).sum()),
    "focus_player": FOCUS_PLAYER,
    "focus_change_pp": {m: [round(float(fc.loc[m, c]), 1) for c in ("estimate", "ci_low", "ci_high")]
                        for m in fc.index},
    "focus_p": {m: round(float(fc.loc[m, "p_value"]), 3) for m in fc.index},
    "focus_p_holm": {m: round(float(fc.loc[m, "p_adj"]), 3) for m in fc.index},
    "teams_holm_significant": teams.loc[teams["p_adj"] < 0.05, ["team", "method"]].values.tolist(),
}
(TABLE_DIR / "key_numbers.json").write_text(json.dumps(key, indent=2))
print(json.dumps(key, indent=2))


# --------------------------------------------------------------------------------------
# 8. Optional: robustness with our own shot quality model
# --------------------------------------------------------------------------------------
if OWN_SQ_FILE.exists():
    own = pd.read_csv(OWN_SQ_FILE)[["id", OWN_SQ_COLUMN]]
    s2 = shots.merge(own, on="id", how="left")
    rob = inf.over_expected_change(s2, "made", OWN_SQ_COLUMN, "shooterId", "gameId", (GAME_A, GAME_B),
                                   min_n=MIN_SHOTS_PER_GAME)
    rob.insert(1, "player", rob["group"].map(player_names))
    print("Rematch with our own shot quality model:\n", rob.round(3).to_string(index=False))
    rob.to_csv(TABLE_DIR / "rematch_change_own_sq.csv", index=False)
    # Expect: the same picture: Bell-Haynes the largest change (about +38 pp, p ~0.1 in a test
    # run), all others clearly compatible with chance.
else:
    print(f"{OWN_SQ_FILE} not found: run scripts/fit_sq_models.py for the robustness check.")
