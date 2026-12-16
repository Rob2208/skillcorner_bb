"""
SkillCorner basketball open data: loading, cleaning and shot features.

This is the only module that knows about the SkillCorner data format. It turns the raw
files into one table with one row per shot: outcome, SkillCorner's shot quality, and
event and tracking features. Everything downstream (``sqmodel``, ``inference``, ``plots``)
works on such a table and is sport-agnostic.

Conventions (see the data repository's documentation):
  * Event locations are normalised: the offensive hoop is at negative x, the hoop centre
    is at (HOOP_X, 0), verified from the ``distance`` field.
  * Tracking coordinates are raw camera coordinates in feet, origin at court centre,
    25 fps; ``frameIdx`` matches the event ``startFrame``.
"""

from __future__ import annotations

import gzip
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .sqmodel import FeatureSet

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
FPS = 25
HOOP_X = -40.75                 # event coordinates, verified from `distance`
HOOP = np.array([HOOP_X, 0.0])
BASELINE_X = -45.93             # FIBA court: 28 m long -> 45.93 ft half length
PAINT_LEN = 19.03               # FIBA key: 5.8 m from the baseline
PAINT_HALF_WIDTH = 8.04         # FIBA key: 4.9 m wide

CONTEST_ORDER = {"open": 0, "light": 1, "average": 2, "plus": 3, "blocked": 3}
# 'blocked' is merged into 'plus': a block implies a miss (outcome leakage).

SHOT_FAMILY = {
    "dunk": "rim", "tip": "rim", "layup": "rim", "lob": "rim",
    "catchAndShoot": "jumper", "dribblePullUp": "jumper", "stepback": "jumper",
    "shake_and_raise": "jumper", "shakeAndRaise": "jumper", "offMove": "jumper",
    "post_fadeaway": "jumper", "postFadeaway": "jumper",
    "floater": "touch", "hook": "touch", "leaner": "touch",
}


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------
def match_dirs(data_root: str | Path) -> list[Path]:
    root = Path(data_root) / "data" / "matches"
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No match folders found under {root}")
    return dirs


def load_shots(data_root: str | Path) -> pd.DataFrame:
    """
    Load the shot events of all games.

    Parameters
    ----------
    data_root : str or Path
        Root of the opendata-basketball repository (contains ``data/``).

    Returns
    -------
    pandas.DataFrame
        One row per shot with all fields of the dynamic events file plus ``made`` (0/1).
    """
    frames = []
    for d in match_dirs(data_root):
        gid = d.name
        with open(d / f"{gid}_dynamic_events.json") as f:
            ev = json.load(f)
        frames.append(pd.DataFrame(ev["shots"]))
    shots = pd.concat(frames, ignore_index=True)
    shots["made"] = shots["outcome"].astype(bool).astype(int)
    return shots


def load_names(data_root: str | Path) -> tuple[dict, dict]:
    """
    Player and team names from the game_data files.

    Returns
    -------
    players : dict
        playerId -> "First Last".
    teams : dict
        teamId -> team name.
    """
    players, teams = {}, {}
    for d in match_dirs(data_root):
        with open(d / f"{d.name}_game_data.json") as f:
            g = json.load(f)
        for side in ("homeTeam", "awayTeam"):
            t = g[side]
            teams[t["teamId"]] = t.get("teamName")
            for p in t["players"]:
                players[p["playerId"]] = f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
    return players, teams


def apply_player_aliases(shots: pd.DataFrame, data_root: str | Path) -> pd.DataFrame:
    """
    Map duplicate player ids to their canonical id (``data/player_id_aliases.csv``).

    Returns
    -------
    pandas.DataFrame
        Copy of ``shots`` with ``shooterId`` replaced by the canonical id.
    """
    path = Path(data_root) / "data" / "player_id_aliases.csv"
    if not path.exists():
        return shots
    al = pd.read_csv(path)
    if not {"player_id", "canonical_player_id"} <= set(al.columns):
        warnings.warn(f"Unexpected columns in {path}: {list(al.columns)}; aliases ignored.")
        return shots
    mapping = dict(zip(al["player_id"], al["canonical_player_id"]))
    shots = shots.copy()
    shots["shooterId"] = shots["shooterId"].replace(mapping)
    return shots


def clean_shots(shots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove shots that are not usable field-goal attempts.

    Rules: fouled misses (not field-goal attempts), shots without contest level,
    SkillCorner shot quality or location, and heaves.

    Returns
    -------
    cleaned : pandas.DataFrame
        Remaining shots, new RangeIndex.
    report : pandas.DataFrame
        Rows matched and newly removed per rule.
    """
    df = shots.copy()
    rules = {
        "fouled_miss": df["fouled"].fillna(False).astype(bool) & (df["made"] == 0),
        "missing_contest": df["contestLevel"].isna(),
        "missing_skillcorner_sq": df["shotQuality"].isna(),
        "missing_location": ~df["location"].apply(lambda v: isinstance(v, (list, tuple)) and len(v) == 2),
        "heave": (df["shotType"] == "heave") | (df["complexShotType"] == "heave"),
    }
    drop = np.zeros(len(df), dtype=bool)
    rows = []
    for name, mask in rules.items():
        mask = mask.to_numpy()
        rows.append({"rule": name, "matched": int(mask.sum()), "newly_removed": int((mask & ~drop).sum())})
        drop |= mask
    report = pd.DataFrame(rows)
    report.loc[len(report)] = {"rule": "kept", "matched": int((~drop).sum()), "newly_removed": np.nan}
    return df.loc[~drop].reset_index(drop=True), report


# --------------------------------------------------------------------------
# Event features
# --------------------------------------------------------------------------
def add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add pre-shot event features (location, contest, shot creation, clock).

    Fields that leak the outcome are deliberately not used: ``assisted`` (only true for
    makes), ``blocked``/``blockerId``, ``fouled`` (after dropping fouled misses only makes
    remain fouled) and ``contestLevel == "blocked"`` (merged into "plus").
    SkillCorner's own ``shotQuality`` is kept as ``sq_skillcorner`` (0-1 scale), never as
    a feature.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with feature columns added.
    """
    df = df.copy()
    loc = np.array(df["location"].tolist(), dtype=float)
    dx, dy = loc[:, 0] - HOOP_X, loc[:, 1]
    df["loc_x"], df["loc_y"] = loc[:, 0], loc[:, 1]
    df["dist_hoop"] = np.hypot(dx, dy)                       # equals `distance`
    # angle from the baseline-to-baseline axis: 0 = straight on, 90 = baseline
    df["abs_angle"] = np.degrees(np.arctan2(np.abs(dy), np.abs(dx) + 1e-9))
    df.loc[dx < 0, "abs_angle"] = 90.0                        # behind the backboard plane
    df["three"] = df["three"].astype(int)
    df["contest_ord"] = df["contestLevel"].map(CONTEST_ORDER).astype(float)
    df["catch_and_shoot"] = df["catchAndShoot"].astype(float)          # NaN kept
    df["release_time"] = df["releaseTime"].clip(upper=10)               # long touches capped
    df["dribbles_before"] = df["dribblesBefore"].clip(upper=10)
    df["shot_clock"] = df["shotClock"]
    df["assist_opp"] = df["assistOpp"].astype(float)
    df["created_from_paint"] = df["createdFromPaint"].astype(float)
    df["def_dist_event"] = df["closestDefDist"].clip(upper=25)
    df["log_def_dist_event"] = np.log1p(df["def_dist_event"])
    df["game_clock"] = df["startGameClock"]
    df["late_period"] = (df["startGameClock"] < 120).astype(int)
    df["overtime"] = (df["period"] > 4).astype(int)
    df["shot_family"] = df["complexShotType"].map(SHOT_FAMILY).fillna("other")
    df["shot_type_cat"] = df["complexShotType"].fillna("unknown")
    df["sq_skillcorner"] = df["shotQuality"] / 100.0
    return df


# --------------------------------------------------------------------------
# Tracking features
# --------------------------------------------------------------------------
_FRAME_RE = re.compile(r'"frameIdx"\s*:\s*(\d+)')

# Sign changes (sx, sy) that can map camera coordinates to event coordinates:
# identity, 180 deg rotation, and the two mirrors.
_TRANSFORMS = [(1, 1), (-1, -1), (-1, 1), (1, -1)]


def read_tracking_frames(path: str | Path, needed: set[int]) -> dict[int, dict]:
    """
    Stream a {gameId}_tracking_data.jsonl.gz file and keep only the frames whose
    frameIdx is in `needed` (parsing every frame of a game is slow).
    """
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            m = _FRAME_RE.search(line)
            if m is None or int(m.group(1)) not in needed:
                continue
            fr = json.loads(line)
            out[int(fr["frameIdx"])] = fr
    return out


def _players_in_frame(fr: dict) -> dict[int, dict]:
    """playerId -> {'xy', 'speed', 'det', 'err', 'side'} for one frame."""
    res = {}
    for side in ("homePlayers", "awayPlayers"):
        for p in fr.get(side) or []:
            xyz = p.get("xyz")
            if xyz is None or len(xyz) < 2:
                continue
            res[int(p["playerId"])] = {
                "xy": np.array(xyz[:2], dtype=float), "speed": p.get("speed", np.nan),
                "det": p.get("isDetected", np.nan), "err": p.get("predError", np.nan), "side": side,
            }
    return res


def _nearest_frame(frames: dict[int, dict], t: int, shooter: int, max_off: int = 3):
    """Frame t (or the closest within +-max_off frames) in which the shooter is tracked."""
    for off in [0] + [s * k for k in range(1, max_off + 1) for s in (-1, 1)]:
        fr = frames.get(t + off)
        if fr is not None:
            pl = _players_in_frame(fr)
            if shooter in pl:
                return t + off, fr, pl
    return None, None, None


def _geometry(s_xy, def_xy, tm_xy):
    """Static spatial features at the release frame (normalised coordinates)."""
    u = HOOP - s_xy
    dh = np.linalg.norm(u)
    uhat = u / max(dh, 1e-6)
    f = {}
    dv = def_xy - s_xy
    dd = np.linalg.norm(dv, axis=1)
    order = np.argsort(dd)
    f["trk_def1_dist"] = dd[order[0]] if len(dd) > 0 else np.nan
    f["trk_def2_dist"] = dd[order[1]] if len(dd) > 1 else np.nan
    f["trk_n_def_3ft"] = float((dd < 3).sum())
    f["trk_n_def_6ft"] = float((dd < 6).sum())
    f["trk_def_density"] = float(np.sum(1.0 / np.maximum(dd, 1.0)))
    proj = dv @ uhat                                      # along shooter -> hoop
    perp = np.abs(uhat[0] * dv[:, 1] - uhat[1] * dv[:, 0])
    cosang = proj / np.maximum(dd, 1e-6)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    f["trk_def1_angle"] = ang[order[0]] if len(dd) > 0 else np.nan   # 0 = between shooter and hoop
    in_lane = (proj > 0) & (proj < dh)
    f["trk_n_def_cone"] = float((in_lane & (ang < 30)).sum())
    f["trk_lane_min_dist"] = float(min(perp[in_lane].min(), 30.0)) if in_lane.any() else 30.0
    dhoop_def = np.linalg.norm(def_xy - HOOP, axis=1)
    f["trk_rim_protectors"] = float((dhoop_def < 8).sum())
    f["trk_def_nearest_hoop"] = float(dhoop_def.min()) if len(dhoop_def) else np.nan
    if len(tm_xy):
        in_paint = (tm_xy[:, 0] < BASELINE_X + PAINT_LEN) & (np.abs(tm_xy[:, 1]) < PAINT_HALF_WIDTH)
        f["trk_off_in_paint"] = float(in_paint.sum())
        f["trk_off_spacing"] = float(np.linalg.norm(tm_xy - HOOP, axis=1).mean())
    else:
        f["trk_off_in_paint"] = np.nan
        f["trk_off_spacing"] = np.nan
    return f, uhat, (order[0] if len(dd) else None)


def tracking_features_for_game(shots_game: pd.DataFrame, tracking_path: str | Path,
                               release_col: str = "startFrame",
                               vel_win: int = 5, pre_win: int = FPS) -> pd.DataFrame:
    """
    Tracking features for all shots of one game.

    Release frame = `release_col` (default startFrame; endFrame - startFrame grows
    with shot distance like ball flight time, so startFrame looks like the release).
    Orientation: for each shot we pick the sign change (of the 4 candidates) that
    best maps the tracked shooter to the event `location`, then take a majority
    vote per (period, offensive team) so that a single noisy frame cannot flip a shot.
    """
    t0s = shots_game[release_col].astype(int).to_numpy()
    needed = set()
    for t in t0s:
        needed.update(range(t - pre_win - 3, t + 4))
    frames = read_tracking_frames(tracking_path, needed)

    # pass 1: orientation candidates per shot
    best_tf = {}
    for idx, sh in shots_game.iterrows():
        t, fr, pl = _nearest_frame(frames, int(sh[release_col]), int(sh["shooterId"]))
        if fr is None:
            continue
        p = pl[int(sh["shooterId"])]["xy"]
        e = np.asarray(sh["location"], dtype=float)
        d = [np.linalg.norm(np.array(tf) * p - e) for tf in _TRANSFORMS]
        best_tf[idx] = _TRANSFORMS[int(np.argmin(d))]
    vote = {}
    for idx, tf in best_tf.items():
        key = (shots_game.at[idx, "period"], shots_game.at[idx, "offTeamId"])
        vote.setdefault(key, []).append(tf)
    vote = {k: max(set(v), key=v.count) for k, v in vote.items()}

    rows = []
    for idx, sh in shots_game.iterrows():
        shooter = int(sh["shooterId"])
        row = {"_idx": idx}
        t, fr, pl = _nearest_frame(frames, int(sh[release_col]), shooter)
        key = (sh["period"], sh["offTeamId"])
        if fr is None or key not in vote:
            row["trk_available"] = 0
            rows.append(row)
            continue
        tf = np.array(vote[key], dtype=float)
        me = pl[shooter]
        s_xy = tf * me["xy"]
        def_side = "awayPlayers" if me["side"] == "homePlayers" else "homePlayers"
        defs = {pid: v for pid, v in pl.items() if v["side"] == def_side}
        tms = {pid: v for pid, v in pl.items() if v["side"] == me["side"] and pid != shooter}
        def_ids = list(defs)
        def_xy = np.array([tf * defs[i]["xy"] for i in def_ids]).reshape(-1, 2)
        tm_xy = np.array([tf * v["xy"] for v in tms.values()]).reshape(-1, 2)

        geo, uhat, j1 = _geometry(s_xy, def_xy, tm_xy)
        row.update(geo)
        row["trk_available"] = 1
        row["trk_frame_offset"] = t - int(sh[release_col])
        row["trk_transform"] = f"{int(tf[0])},{int(tf[1])}"
        row["trk_match_dist"] = float(np.linalg.norm(s_xy - np.asarray(sh["location"], float)))
        row["trk_shooter_dist_hoop"] = float(np.linalg.norm(HOOP - s_xy))
        row["trk_shooter_detected"] = me["det"]
        row["trk_shooter_speed"] = me["speed"]
        ball = fr.get("ball") or {}
        if ball.get("xyz"):
            b = np.asarray(ball["xyz"], dtype=float)
            row["trk_ball_shooter_dist"] = float(np.linalg.norm(tf * b[:2] - s_xy))
            row["trk_ball_z"] = float(b[2]) if len(b) > 2 else np.nan
        def1_id = def_ids[j1] if j1 is not None else None
        if def1_id is not None:
            row["trk_def1_speed"] = defs[def1_id]["speed"]
            row["trk_def1_is_event_def"] = float(def1_id == sh.get("closestDefId"))

        # motion: short window (velocity) and 1 s window (approach / closeout)
        _, _, pl_v = _nearest_frame(frames, t - vel_win, shooter, max_off=1)
        if pl_v is not None:
            v = (s_xy - tf * pl_v[shooter]["xy"]) / (vel_win / FPS)
            row["trk_shooter_v_hoop"] = float(v @ uhat)                       # + = towards hoop
            row["trk_shooter_v_lat"] = float(abs(uhat[0] * v[1] - uhat[1] * v[0]))
            if def1_id is not None and def1_id in pl_v:
                d_now = np.linalg.norm(tf * defs[def1_id]["xy"] - s_xy)
                d_before = np.linalg.norm(tf * pl_v[def1_id]["xy"] - tf * pl_v[shooter]["xy"])
                row["trk_def1_closing"] = float((d_before - d_now) / (vel_win / FPS))  # + = closing
        _, _, pl_p = _nearest_frame(frames, t - pre_win, shooter, max_off=3)
        if pl_p is not None:
            s_pre = tf * pl_p[shooter]["xy"]
            row["trk_shooter_approach_1s"] = float(np.linalg.norm(HOOP - s_pre) - np.linalg.norm(HOOP - s_xy))
            row["trk_shooter_travel_1s"] = float(np.linalg.norm(s_xy - s_pre))
            if def1_id is not None and def1_id in pl_p:
                row["trk_def1_dist_1s_before"] = float(np.linalg.norm(tf * pl_p[def1_id]["xy"] - s_pre))
        rows.append(row)
    return pd.DataFrame(rows).set_index("_idx")


def add_tracking_features(df: pd.DataFrame, data_root: str | Path, release_col: str = "startFrame",
                          verbose: bool = True) -> pd.DataFrame:
    """
    Add tracking features (columns ``trk_*``) computed around each shot's release frame.

    Streams every tracking file once (slow: minutes). Use :func:`build_shot_table` with a
    cache directory to compute them only once.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned shots with event features.
    data_root : str or Path
        Root of the opendata-basketball repository; tracking files must be pulled with Git LFS.
    release_col : {"startFrame", "endFrame"}, default "startFrame"
        Event field used as the release frame.

    Returns
    -------
    pandas.DataFrame
    """
    parts = []
    for gid, g in df.groupby("gameId"):
        path = Path(data_root) / "data" / "matches" / str(gid) / f"{gid}_tracking_data.jsonl.gz"
        if not path.exists() or path.stat().st_size < 10_000:
            warnings.warn(f"Tracking file missing or a Git LFS pointer: {path}")
            continue
        if verbose:
            print(f"  tracking features game {gid} ({len(g)} shots)")
        parts.append(tracking_features_for_game(g, path, release_col=release_col))
    if not parts:
        raise RuntimeError("No tracking files could be read (did you run `git lfs pull`?)")
    trk = pd.concat(parts)
    out = df.join(trk, how="left")
    out["trk_available"] = out["trk_available"].fillna(0)
    if "trk_def1_dist" in out:
        out["log_trk_def1_dist"] = np.log1p(out["trk_def1_dist"].clip(upper=25))
    return out


def tracking_diagnostics(df: pd.DataFrame) -> pd.Series:
    """
    Sanity checks for frame alignment and court orientation of the tracking features.

    If frames and orientation are aligned, the shooter-vs-event distance is ~0-2 ft and the
    tracking defender distance correlates strongly with the event ``closestDefDist``.
    """
    d = {}
    d["share_shots_with_tracking"] = df["trk_available"].mean()
    if "trk_match_dist" in df:
        d["median_shooter_vs_event_location_ft"] = df["trk_match_dist"].median()
        d["p90_shooter_vs_event_location_ft"] = df["trk_match_dist"].quantile(0.9)
        d["median_abs_dist_hoop_diff_ft"] = (df["trk_shooter_dist_hoop"] - df["dist_hoop"]).abs().median()
        d["corr_trk_def1_vs_event_closestDefDist"] = df[["trk_def1_dist", "def_dist_event"]].corr().iloc[0, 1]
        d["share_trk_def1_equals_event_closestDefId"] = df["trk_def1_is_event_def"].mean()
        d["median_ball_shooter_dist_ft"] = df.get("trk_ball_shooter_dist", pd.Series(np.nan)).median()
        d["share_frame_offset_nonzero"] = (df["trk_frame_offset"].fillna(0) != 0).mean()
        for k, v in df["trk_transform"].value_counts(normalize=True).items():
            d[f"share_transform_{k}"] = v
    return pd.Series(d)



# --------------------------------------------------------------------------
# Feature sets (column lists for the SQ model and for Z in residualized inference)
# --------------------------------------------------------------------------
LOCATION = FeatureSet("location", ["dist_hoop", "abs_angle", "three"])

EVENT_NUMERIC = ["dist_hoop", "abs_angle", "three", "loc_x", "def_dist_event", "contest_ord",
                 "catch_and_shoot", "release_time", "dribbles_before", "shot_clock", "assist_opp",
                 "created_from_paint", "game_clock", "late_period", "overtime"]
TRACKING_NON_REDUNDANT = ["trk_def2_dist", "trk_n_def_6ft", "trk_def1_angle", "trk_n_def_cone",
                          "trk_lane_min_dist", "trk_rim_protectors", "trk_def_nearest_hoop",
                          "trk_off_in_paint", "trk_off_spacing", "trk_shooter_v_hoop",
                          "trk_shooter_v_lat", "trk_def1_closing", "trk_shooter_approach_1s",
                          "trk_def1_dist_1s_before"]

# Small sets: one strong variable per mechanism (where, how contested, how created) plus,
# with tracking, the two motion features that are not already in the event data.
SMALL_EVENT = FeatureSet(
    "small",
    numeric=["dist_hoop", "abs_angle", "three", "log_def_dist_event", "contest_ord",
             "catch_and_shoot", "dribbles_before"],
    categorical=["shot_family"],
)
SMALL_COMBINED = FeatureSet(
    "small_combined",
    numeric=SMALL_EVENT.numeric + ["trk_def1_closing", "trk_shooter_v_hoop"],
    categorical=["shot_family"],
)
# Extensive sets: all event features (+ the tracking features that are not redundant with
# the event data, e.g. trk_def1_dist duplicates closestDefDist).
EXTENSIVE_EVENT = FeatureSet("extensive", EVENT_NUMERIC, ["shot_type_cat"])
EXTENSIVE_COMBINED = FeatureSet("extensive_combined", EVENT_NUMERIC + TRACKING_NON_REDUNDANT,
                                ["shot_type_cat"])


def feature_sets(use_tracking: bool = True) -> dict[str, FeatureSet]:
    """
    The three feature sets used in the project.

    Parameters
    ----------
    use_tracking : bool, default True
        If True, the small and extensive sets include tracking features.

    Returns
    -------
    dict
        {"location", "small", "extensive"} -> FeatureSet.
    """
    if use_tracking:
        return {"location": LOCATION, "small": SMALL_COMBINED, "extensive": EXTENSIVE_COMBINED}
    return {"location": LOCATION, "small": SMALL_EVENT, "extensive": EXTENSIVE_EVENT}


# --------------------------------------------------------------------------
# One call for the analysis table
# --------------------------------------------------------------------------
def build_shot_table(data_root: str | Path, tracking: bool = True, cache_dir: str | Path | None = None,
                     release_col: str = "startFrame", verbose: bool = True) -> dict:
    """
    Load, clean and featurise all shots in one call.

    Parameters
    ----------
    data_root : str or Path
        Root of the opendata-basketball repository.
    tracking : bool, default True
        Add tracking features (requires the tracking files, ``git lfs pull``).
    cache_dir : str or Path, optional
        Directory for a cache of the tracking features (computing them takes minutes).
        Delete the cache file after changing the tracking feature code.
    release_col : {"startFrame", "endFrame"}, default "startFrame"
        Event field used as the release frame.

    Returns
    -------
    dict with keys
        ``shots`` : pandas.DataFrame, one row per shot (``made``, ``sq_skillcorner``, features)
        ``players``, ``teams`` : dict, id -> name
        ``cleaning_report`` : pandas.DataFrame
        ``tracking_diagnostics`` : pandas.Series or None
    """
    shots = apply_player_aliases(load_shots(data_root), data_root)
    players, teams = load_names(data_root)
    df, report = clean_shots(shots)
    df = add_event_features(df)
    diag = None
    if tracking:
        cache = Path(cache_dir) / f"tracking_features_{release_col}.pkl" if cache_dir else None
        if cache is not None and cache.exists():
            trk = pd.read_pickle(cache)
            if verbose:
                print(f"Loaded tracking features from cache {cache}")
        else:
            full = add_tracking_features(df, data_root, release_col=release_col, verbose=verbose)
            trk = full[[c for c in full.columns if c.startswith(("trk_", "log_trk_"))]].assign(
                id=full["id"].to_numpy())
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                trk.to_pickle(cache)
        df = df.merge(trk, on="id", how="left")
        diag = tracking_diagnostics(df)
    df["player"] = df["shooterId"].map(players)
    df["team"] = df["offTeamId"].map(teams)
    return {"shots": df, "players": players, "teams": teams, "cleaning_report": report,
            "tracking_diagnostics": diag}
