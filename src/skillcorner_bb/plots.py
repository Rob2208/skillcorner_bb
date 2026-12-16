"""
Figures for expected-value inference, built from the tables returned by ``inference``.

Sport-agnostic: axis labels default to basketball wording but every text element is an
argument. Every plotting function accepts ``title``, ``subtitle``, axis labels and limits,
``colors`` (overrides of the theme), ``preset`` ("readme" or "video") and ``ax`` (draw
into an existing axes; title/subtitle then go to the axes), and returns the figure.

Colour logic: one primary colour (default #38761d) for the main estimate, a second,
lighter green (#6aa84f) for comparisons, always combined with a different marker so the
two are not distinguished by colour alone; everything not highlighted is grey.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

THEME = {
    "primary": "#38761d",      # main colour
    "secondary": "#6aa84f",    # comparison colour (validated against primary, also for CVD)
    "muted": "#b0b0b0",        # non-highlighted marks
    "muted_light": "#dcdcdc",  # range bars, light fills
    "text": "#1a1a1a",
    "text2": "#666666",
    "grid": "#ebebeb",
    "font": None,              # e.g. "Inter"; None = matplotlib default
}

PRESETS = {
    "readme": {"width": 10.0, "dpi": 160, "font": 10, "title": 14, "subtitle": 10, "label": 10,
               "tick": 9, "annot": 8.5, "marker": 7, "lw": 1.8, "row_height": 0.55},
    "video": {"figsize": (16, 9), "dpi": 120, "font": 17, "title": 28, "subtitle": 17, "label": 18,
              "tick": 16, "annot": 15, "marker": 12, "lw": 3.0, "row_height": None},
}

# How each inference method is drawn in comparisons: (colour key, marker, filled)
METHOD_STYLE = {
    "naive": ("primary", "o", True),
    "bootstrap": ("secondary", "s", True),
    "residualized": ("primary", "D", False),
}
METHOD_LABEL = {"naive": "naive", "bootstrap": "parametric bootstrap", "residualized": "residualized"}


def set_theme(**kwargs):
    """Change theme entries for all following plots, e.g. ``set_theme(primary="#1155cc")``."""
    THEME.update(kwargs)


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------
def _c(colors, key):
    return (colors or {}).get(key, THEME[key])


def _rc(preset):
    import matplotlib as mpl
    P = PRESETS[preset]
    rc = {"font.size": P["font"], "axes.labelsize": P["label"], "xtick.labelsize": P["tick"],
          "ytick.labelsize": P["tick"]}
    if THEME["font"]:
        rc["font.family"] = THEME["font"]
    return mpl.rc_context(rc)


def _new_fig(preset, n_rows=None, ncols=1, height=None, width_ratios=None, square=False):
    import matplotlib.pyplot as plt
    P = PRESETS[preset]
    if "figsize" in P:
        figsize = P["figsize"]
    elif square:
        figsize = (P["width"] * 0.8, P["width"] * 0.8)
    else:
        h = height if height is not None else (P["row_height"] * (n_rows or 8) + 2.2)
        figsize = (P["width"], h)
    fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=P["dpi"], squeeze=False, sharey=ncols > 1,
                             gridspec_kw={"width_ratios": width_ratios} if width_ratios else None)
    return fig, axes[0]


def _style_ax(ax, colors=None, xgrid=True, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(_c(colors, "muted"))
    ax.tick_params(colors=_c(colors, "text2"))
    ax.xaxis.label.set_color(_c(colors, "text2"))
    ax.yaxis.label.set_color(_c(colors, "text2"))
    ax.set_axisbelow(True)
    if xgrid:
        ax.grid(axis="x", color=_c(colors, "grid"), lw=0.8)
    if ygrid:
        ax.grid(axis="y", color=_c(colors, "grid"), lw=0.8)


def _titles(fig, ax_given, ax, title, subtitle, preset, colors):
    P = PRESETS[preset]
    if ax_given:
        if title:
            ax.set_title(title, loc="left", fontsize=P["label"] + 1, color=_c(colors, "text"), fontweight="bold")
        return
    top = 0.985
    if title:
        fig.text(0.012, top, title, ha="left", va="top", fontsize=P["title"], fontweight="bold",
                 color=_c(colors, "text"))
    if subtitle:
        fig.text(0.012, top - (0.055 if preset == "readme" else 0.065) * (11 / fig.get_size_inches()[1]) ** 0.5,
                 subtitle, ha="left", va="top", fontsize=P["subtitle"], color=_c(colors, "text2"),
                 linespacing=1.35)


def _layout(fig, ax_given, title, subtitle, preset):
    if ax_given:
        return
    h = fig.get_size_inches()[1]
    n_sub = 0 if not subtitle else subtitle.count("\n") + 1
    head = (0.45 if title else 0) + 0.28 * n_sub * (PRESETS[preset]["subtitle"] / 10) + 0.25
    fig.tight_layout(rect=(0, 0, 1, 1 - head / h))


def _label(g, labels):
    return labels.get(g, str(g)) if labels else str(g)


def save_figure(fig, path, preset: str = "readme"):
    """Save with the preset's resolution (video: 1920 x 1080 px)."""
    fig.savefig(path, dpi=PRESETS[preset]["dpi"], facecolor="white")


# --------------------------------------------------------------------------
# 1. Expected rate vs over expected ("shot quality vs shot making")
# --------------------------------------------------------------------------
def plot_quality_vs_making(quality: pd.DataFrame, making: pd.DataFrame, labels: dict | None = None,
                           highlight=None, label_mode: str = "highlight", groups=None,
                           show_intervals: bool = True, equal_scale: bool = True, iso_lines: bool = True,
                           iso_label: str = "FG {v}%", title: str | None = None, subtitle: str | None = None,
                           xlabel: str = "Shot quality: mean expected FG% (%)",
                           ylabel: str = "Shot making: FG% minus expected (pp)",
                           xlim=None, ylim=None, colors: dict | None = None, preset: str = "readme", ax=None):
    """
    Each group as a point: x = expected rate, y = over expected, with both intervals.

    With ``equal_scale`` (default) one percentage point has the same length on both axes and
    both axes span the same range, so interval lengths can be compared visually.

    Parameters
    ----------
    quality : pandas.DataFrame
        Output of :func:`inference.expected_rate`.
    making : pandas.DataFrame
        Output of :func:`inference.over_expected` (one method).
    labels : dict, optional
        group -> display name.
    highlight : list, optional
        Groups drawn in colour (with labels); all others grey.
    label_mode : {"highlight", "all", "none"}, default "highlight"
    groups : list, optional
        Subset of groups to draw (e.g. for build-up sequences in a video).
    show_intervals : bool, default True
    equal_scale : bool, default True
    iso_lines : bool, default True
        Dotted lines of equal actual rate (x + y = const), labelled with ``iso_label``.
    """
    import matplotlib.pyplot as plt
    P = PRESETS[preset]
    d = quality[["group", "n", "estimate", "ci_low", "ci_high"]].merge(
        making[["group", "estimate", "ci_low", "ci_high"]], on="group", suffixes=("_x", "_y"))
    if groups is not None:
        d = d[d["group"].isin(groups)]
    hl = set(highlight or [])
    with _rc(preset):
        ax_given = ax is not None
        # tight data ranges; with equal_scale the aspect ratio is 1:1, so the figure becomes
        # as tall/narrow as the data are (that shape is part of the message)
        x0, x1 = d["ci_low_x"].min(), d["ci_high_x"].max()
        y0, y1 = min(d["ci_low_y"].min(), 0), max(d["ci_high_y"].max(), 0)
        pad = 0.06 * max(x1 - x0, y1 - y0)
        xl = xlim or (x0 - pad, x1 + pad)
        yl = ylim or (y0 - pad, y1 + pad)
        if ax_given:
            fig = ax.figure
        else:
            import matplotlib.pyplot as plt
            if "figsize" in P:
                fig, ax = plt.subplots(figsize=P["figsize"], dpi=P["dpi"])
            else:
                plot_h = 7.5
                plot_w = plot_h * (xl[1] - xl[0]) / (yl[1] - yl[0]) if equal_scale else 6.5
                fig, ax = plt.subplots(figsize=(max(plot_w + 4.2, 7.5), plot_h + 2.4), dpi=P["dpi"])
        if iso_lines:
            step = 10
            for v in np.arange(10, 100, step):
                xs = np.array(xl)
                ax.plot(xs, v - xs, color=_c(colors, "muted_light"), lw=1, ls=":", zorder=0)
                yv = v - xl[1]
                if yl[0] + 0.03 * (yl[1] - yl[0]) < yv < yl[1] - 0.03 * (yl[1] - yl[0]):
                    ax.text(xl[1], yv, iso_label.format(v=int(v)) + " ", color=_c(colors, "muted"),
                            fontsize=P["annot"] * 0.85, ha="right", va="bottom")
        ax.axhline(0, color=_c(colors, "muted"), lw=1, zorder=1)
        for _, r in d.sort_values("group", key=lambda s: s.isin(hl)).iterrows():
            on = (not hl) or (r["group"] in hl)
            col = _c(colors, "primary") if on else _c(colors, "muted")
            if show_intervals:
                ax.plot([r["ci_low_x"], r["ci_high_x"]], [r["estimate_y"]] * 2, color=col,
                        lw=P["lw"] * (1.2 if on else 0.8), solid_capstyle="round", zorder=2 + on)
                ax.plot([r["estimate_x"]] * 2, [r["ci_low_y"], r["ci_high_y"]], color=col,
                        lw=P["lw"] * (1.2 if on else 0.8), solid_capstyle="round", zorder=2 + on)
            ax.plot(r["estimate_x"], r["estimate_y"], "o", ms=P["marker"] * (1.15 if on else 0.9), color=col,
                    mec="white", mew=1.5, zorder=4 + on)
            if label_mode == "all" or (label_mode == "highlight" and r["group"] in hl):
                ax.annotate(f"{_label(r['group'], labels)} ({int(r['n'])})", (r["estimate_x"], r["estimate_y"]),
                            xytext=(8, 6), textcoords="offset points", fontsize=P["annot"],
                            color=_c(colors, "text") if on else _c(colors, "text2"),
                            fontweight="bold" if on and hl else "normal", zorder=6)
        if xl:
            ax.set_xlim(xl)
        if yl:
            ax.set_ylim(yl)
        if equal_scale:
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _style_ax(ax, colors)
        _titles(fig, ax_given, ax, title, subtitle, preset, colors)
        _layout(fig, ax_given, title, subtitle, preset)
    return fig


# --------------------------------------------------------------------------
# 2. Forest plot (several groups, one or more methods)
# --------------------------------------------------------------------------
def plot_forest(table: pd.DataFrame, methods=("naive",), labels: dict | None = None, highlight=None,
                order=None, sort_by: str = "naive", show_n: bool = True, mark_adjusted: bool = True,
                ref: float = 0.0, title: str | None = None, subtitle: str | None = None,
                xlabel: str = "Actual minus expected per attempt (pp), 95% CI", xlim=None,
                colors: dict | None = None, preset: str = "readme", ax=None, legend_loc: str = "lower right"):
    """
    Estimates with intervals per group; several inference methods side by side.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`inference.over_expected`, possibly several methods concatenated
        (column ``method``).
    methods : sequence of str, default ("naive",)
        Methods to draw (styles from ``METHOD_STYLE``).
    labels : dict, optional
        group -> display name.
    highlight : list, optional
        Groups in colour; others grey.
    order : list, optional
        Row order (top to bottom); default sorted by the estimate of ``sort_by``.
    mark_adjusted : bool, default True
        Mark estimates with ``p_adj < 0.05`` (if the column exists) with a star.
    """
    P = PRESETS[preset]
    t = table[table["method"].isin(methods)]
    if order is None:
        base = t[t["method"] == (sort_by if sort_by in methods else methods[0])]
        order = base.sort_values("estimate", ascending=False)["group"].tolist()
    order = list(order)[::-1]                                     # bottom-to-top drawing
    hl = set(highlight or [])
    with _rc(preset):
        ax_given = ax is not None
        if not ax_given:
            fig, axs = _new_fig(preset, n_rows=len(order))
            ax = axs[0]
        fig = ax.figure
        offs = np.linspace(-0.22, 0.22, len(methods)) if len(methods) > 1 else [0.0]
        for j, m in enumerate(methods):
            ck, mk, filled = METHOD_STYLE[m]
            tm = t[t["method"] == m].set_index("group")
            for i, g in enumerate(order):
                if g not in tm.index:
                    continue
                r = tm.loc[g]
                on = (not hl) or (g in hl)
                col = _c(colors, ck) if on else _c(colors, "muted")
                yv = i + offs[j]
                ax.plot([r["ci_low"], r["ci_high"]], [yv, yv], color=col, lw=P["lw"], solid_capstyle="round")
                ax.plot(r["estimate"], yv, marker=mk, ms=P["marker"], mfc=col if filled else "white", mec=col,
                        mew=P["lw"] * 0.9, ls="none", zorder=3)
                if mark_adjusted and "p_adj" in r and r["p_adj"] < 0.05:
                    ax.text(r["ci_high"], yv, "  *", va="center", color=_c(colors, "text"), fontsize=P["annot"] * 1.3)
        ax.axvline(ref, color=_c(colors, "text2"), lw=1)
        n_lookup = t.drop_duplicates("group").set_index("group")["n"] if "n" in t else None
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([_label(g, labels) + (f"  ({int(n_lookup[g])})" if show_n and n_lookup is not None else "")
                            for g in order], color=_c(colors, "text"))
        ax.set_ylim(-0.7, len(order) - 0.3)
        if xlim:
            ax.set_xlim(xlim)
        ax.set_xlabel(xlabel)
        _style_ax(ax, colors, ygrid=False)
        if len(methods) > 1:
            from matplotlib.lines import Line2D
            hdl = [Line2D([], [], color=_c(colors, METHOD_STYLE[m][0]), marker=METHOD_STYLE[m][1], lw=P["lw"],
                          mfc=_c(colors, METHOD_STYLE[m][0]) if METHOD_STYLE[m][2] else "white",
                          mec=_c(colors, METHOD_STYLE[m][0]), label=METHOD_LABEL[m]) for m in methods]
            ax.legend(handles=hdl, loc=legend_loc, frameon=False, fontsize=P["annot"])
        _titles(fig, ax_given, ax, title, subtitle, preset, colors)
        _layout(fig, ax_given, title, subtitle, preset)
    return fig


# --------------------------------------------------------------------------
# 3. Change between two periods
# --------------------------------------------------------------------------
def plot_change(change: pd.DataFrame, quality_change: pd.DataFrame | None = None, methods=("naive",),
                panels=("levels", "change", "quality_change"), labels: dict | None = None, highlight=None,
                order=None, period_labels=("Period A", "Period B"), show_p: bool = True,
                title: str | None = None, subtitle: str | None = None,
                xlabels: dict | None = None, xlims: dict | None = None, colors: dict | None = None,
                preset: str = "readme"):
    """
    Change in actual-minus-expected (and optionally in expected rate) between two periods.

    Panels (any subset, in this order):
      "levels"          per-period actual minus expected with intervals (needs the
                        ``level_*`` columns: call over_expected_change with detail=True)
      "change"          change B - A with intervals, one marker per method
      "quality_change"  change in expected rate (output of expected_rate_change)

    Parameters
    ----------
    change : pandas.DataFrame
        Output(s) of :func:`inference.over_expected_change` with ``detail=True``; several
        methods can be concatenated.
    quality_change : pandas.DataFrame, optional
        Output of :func:`inference.expected_rate_change`.
    methods : sequence of str, default ("naive",)
    period_labels : (str, str)
        Legend labels of the two periods.
    show_p : bool, default True
        Print the p-value per method at the right of the change panel.
    xlabels, xlims : dict, optional
        Per panel name.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    P = PRESETS[preset]
    panels = [p for p in panels if p != "quality_change" or quality_change is not None]
    ch = change[change["method"].isin(methods)]
    naive_like = ch[ch["method"] == methods[0]].set_index("group")
    if order is None:
        order = naive_like.sort_values("estimate", ascending=False).index.tolist()
    order = list(order)[::-1]
    hl = set(highlight or [])
    xlabels = {"levels": "Actual minus expected (pp), 95% CI", "change": "Change, B minus A (pp), 95% CI",
               "quality_change": "Change in expected rate (pp), 95% CI", **(xlabels or {})}
    widths = {"levels": 1.0, "change": 1.0, "quality_change": 0.75}
    with _rc(preset):
        if "figsize" in P:
            fig, axes = plt.subplots(1, len(panels), figsize=P["figsize"], dpi=P["dpi"], sharey=True,
                                     gridspec_kw={"width_ratios": [widths[p] for p in panels]})
        else:
            fig, axes = plt.subplots(1, len(panels), figsize=(P["width"] * (0.55 + 0.45 * len(panels) / 2),
                                                               P["row_height"] * 1.6 * len(order) + 2.6),
                                     dpi=P["dpi"], sharey=True,
                                     gridspec_kw={"width_ratios": [widths[p] for p in panels]})
        axes = np.atleast_1d(axes)
        for ax, pnl in zip(axes, panels):
            for i, g in enumerate(order):
                on = (not hl) or (g in hl)
                prim = _c(colors, "primary") if on else _c(colors, "muted")
                if pnl == "levels":
                    r = naive_like.loc[g]
                    for yo, key, fill, col in ((-0.16, "a", "white", _c(colors, "text2") if on else _c(colors, "muted")),
                                               (0.16, "b", prim, prim)):
                        ax.plot([r[f"level_{key}_low"], r[f"level_{key}_high"]], [i + yo] * 2,
                                color=_c(colors, "muted") if key == "a" else col, lw=P["lw"], solid_capstyle="round")
                        ax.plot(r[f"level_{key}"], i + yo, "o", ms=P["marker"], mfc=fill, mec=col, mew=P["lw"] * 0.9,
                                zorder=3)
                    ax.plot([r["level_a"], r["level_b"]], [i - 0.16, i + 0.16], color=_c(colors, "text2"), lw=0.8, ls=":")
                elif pnl == "change":
                    offs = np.linspace(-0.2, 0.2, len(methods)) if len(methods) > 1 else [0.0]
                    ptxt = []
                    for j, m in enumerate(methods):
                        tm = ch[ch["method"] == m].set_index("group")
                        if g not in tm.index:
                            continue
                        r = tm.loc[g]
                        ck, mk, filled = METHOD_STYLE[m]
                        col = _c(colors, ck) if on else _c(colors, "muted")
                        ax.plot([r["ci_low"], r["ci_high"]], [i + offs[j]] * 2, color=col, lw=P["lw"], solid_capstyle="round")
                        ax.plot(r["estimate"], i + offs[j], marker=mk, ms=P["marker"], mfc=col if filled else "white",
                                mec=col, mew=P["lw"] * 0.9, ls="none", zorder=3)
                        ptxt.append(f"{r['p_value']:.2f}")
                    if show_p and ptxt:
                        ax.text(1.02, i, "p = " + " / ".join(ptxt), transform=ax.get_yaxis_transform(),
                                fontsize=P["annot"] * 0.9, va="center", ha="left",
                                color=_c(colors, "text") if on else _c(colors, "text2"))
                else:
                    tq = quality_change.set_index("group")
                    if g in tq.index:
                        r = tq.loc[g]
                        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=prim, lw=P["lw"], solid_capstyle="round")
                        ax.plot(r["estimate"], i, "s", ms=P["marker"] * 0.9, color=prim, mec="white", mew=1.2, zorder=3)
            ax.axvline(0, color=_c(colors, "text2"), lw=1)
            ax.set_xlabel(xlabels[pnl])
            if xlims and pnl in xlims:
                ax.set_xlim(xlims[pnl])
            _style_ax(ax, colors, ygrid=False)
        axes[0].set_yticks(range(len(order)))
        nab = naive_like[["n_a", "n_b"]]
        axes[0].set_yticklabels([f"{_label(g, labels)}\n{int(nab.loc[g, 'n_a'])} / {int(nab.loc[g, 'n_b'])} attempts"
                                 for g in order], color=_c(colors, "text"))
        axes[0].set_ylim(-0.7, len(order) - 0.3)
        # legends above the panels
        if "levels" in panels:
            k = panels.index("levels")
            axes[k].legend(handles=[
                Line2D([], [], marker="o", mfc="white", mec=_c(colors, "text2"), color=_c(colors, "muted"), lw=P["lw"],
                       label=period_labels[0]),
                Line2D([], [], marker="o", mfc=_c(colors, "primary"), mec=_c(colors, "primary"),
                       color=_c(colors, "primary"), lw=P["lw"], label=period_labels[1])],
                loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=P["annot"])
        if "change" in panels and len(methods) > 1:
            k = panels.index("change")
            axes[k].legend(handles=[Line2D([], [], color=_c(colors, METHOD_STYLE[m][0]), marker=METHOD_STYLE[m][1],
                                           lw=P["lw"], mfc=_c(colors, METHOD_STYLE[m][0]) if METHOD_STYLE[m][2] else "white",
                                           mec=_c(colors, METHOD_STYLE[m][0]), label=METHOD_LABEL[m]) for m in methods],
                           loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(methods), frameon=False,
                           fontsize=P["annot"] * 0.95, handlelength=1.5, columnspacing=1.0)
        _titles(fig, False, axes[0], title, subtitle, preset, colors)
        _layout(fig, False, title, subtitle, preset)
        if show_p and "change" in panels and panels[-1] == "change":
            fig.subplots_adjust(right=0.86)
    return fig


# --------------------------------------------------------------------------
# 4. Null distribution of a change (bootstrap)
# --------------------------------------------------------------------------
def plot_null_distribution(null: np.ndarray, observed: float, p_value: float | None = None,
                           title: str | None = None, subtitle: str | None = None,
                           xlabel: str = "Change in actual minus expected (pp)", bins: int = 45,
                           colors: dict | None = None, preset: str = "readme", ax=None):
    """
    Histogram of simulated changes under "no change", with the observed change marked.
    Simulations at least as extreme as observed (either direction) in the primary colour.
    """
    P = PRESETS[preset]
    with _rc(preset):
        ax_given = ax is not None
        if not ax_given:
            fig, axs = _new_fig(preset, height=PRESETS[preset].get("width", 10) * 0.5)
            ax = axs[0]
        fig = ax.figure
        edges = np.linspace(min(np.quantile(null, 0.0005), observed) - 2, max(np.quantile(null, 0.9995), observed) + 2, bins)
        med = np.median(null)
        extreme = np.abs(null - med) >= abs(observed - med)
        ax.hist(null[~extreme], bins=edges, color=_c(colors, "muted_light"), edgecolor="white", lw=0.6)
        ax.hist(null[extreme], bins=edges, color=_c(colors, "primary"), edgecolor="white", lw=0.6)
        ax.axvline(observed, color=_c(colors, "text"), lw=P["lw"])
        lab = f"observed {observed:+.0f} pp" + (f"\np = {p_value:.2f}" if p_value is not None else "")
        right = observed > np.quantile(null, 0.75)
        ax.text(observed, ax.get_ylim()[1] * 0.97, ("" if right else "  ") + lab + ("  " if right else ""),
                ha="right" if right else "left", va="top", fontsize=P["annot"] * 1.1, color=_c(colors, "text"))
        ax.set_yticks([])
        ax.set_xlabel(xlabel)
        _style_ax(ax, colors, xgrid=False, ygrid=False)
        ax.spines["left"].set_visible(False)
        _titles(fig, ax_given, ax, title, subtitle, preset, colors)
        _layout(fig, ax_given, title, subtitle, preset)
    return fig


# --------------------------------------------------------------------------
# 5. Calibration curves of expected-value models
# --------------------------------------------------------------------------
def plot_calibration_curves(y, preds: dict, reference: str | None = None, n_bins: int = 8,
                            title: str | None = None, subtitle: str | None = None,
                            xlabel: str = "Predicted probability (bin mean)", ylabel: str = "Observed rate (95% CI)",
                            colors: dict | None = None, preset: str = "readme", ax=None):
    """
    Reliability diagram: quantile bins of the prediction vs observed rate, one line per model.
    ``reference`` (e.g. an external model) is drawn in dark grey dashed; the first other
    model in the primary colour, the second in the secondary colour, further ones grey.
    """
    P = PRESETS[preset]
    y = np.asarray(y, dtype=float)
    with _rc(preset):
        ax_given = ax is not None
        if not ax_given:
            fig, axs = _new_fig(preset, square=True)
            ax = axs[0]
        fig = ax.figure
        cols = iter([_c(colors, "primary"), _c(colors, "secondary")])
        for name, p in preds.items():
            p = np.asarray(p, dtype=float)
            b = pd.qcut(p, n_bins, labels=False, duplicates="drop")
            d = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            se = np.sqrt(d["y"] * (1 - d["y"]) / d["n"])
            if name == reference:
                kw = dict(color=_c(colors, "text2"), ls="--", marker="o", mfc="white")
            else:
                kw = dict(color=next(cols, _c(colors, "muted")), marker="o")
            ax.errorbar(d["p"], d["y"], yerr=1.96 * se, ms=P["marker"] * 0.8, lw=P["lw"] * 0.9, capsize=0,
                        label=name, **kw)
        ax.plot([0, 1], [0, 1], color=_c(colors, "muted"), lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=P["annot"], loc="upper left")
        _style_ax(ax, colors)
        _titles(fig, ax_given, ax, title, subtitle, preset, colors)
        _layout(fig, ax_given, title, subtitle, preset)
    return fig
