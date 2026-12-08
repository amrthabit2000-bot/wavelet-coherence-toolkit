"""Figures for analyze_series and analyze_pair results.

The functions return matplotlib Figure objects that are not attached to
pyplot, so they can be made in a background thread; save them with
fig.savefig(...) or pass fname=.
"""

import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator

__all__ = ["plot_series", "plot_pair"]


def _period_axis(ax, period):
    yt = [p for p in [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]
          if period[0] <= p <= period[-1] * 1.0001]
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(period[-1], period[0])


def _coi(ax, t, coi, period):
    ax.fill_between(t, np.minimum(coi, period[-1]), period[-1], color="w", alpha=0.55, lw=0)
    ax.plot(t, np.minimum(coi, period[-1]), c="0.15", lw=1)


def _serif_fonts():
    """Times-like fonts that are installed, so that matplotlib does not warn."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    wanted = ["Times New Roman", "Liberation Serif", "Times", "Nimbus Roman", "DejaVu Serif"]
    return [f for f in wanted if f in have] or ["serif"]


PAPER_STYLE = {
    "font.family": _serif_fonts(),
    "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 11.5,
    "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "axes.unicode_minus": False, "savefig.dpi": 300,
}
SERIES_COLORS = ["#B2182B", "#2166AC", "#1B7837", "#762A83", "#E08214"]


def _axis_top(period):
    """Bottom of the period axis: the next power of two if the largest
    period is within 10 % of it (e.g. 62.4 -> 64), else the largest period."""
    top = 2.0 ** np.ceil(np.log2(period[-1]))
    return top if period[-1] >= 0.9 * top else period[-1]


def _period_ticks(ax, pmin, ptop):
    yt = [p for p in [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512] if pmin <= p <= ptop]
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(ptop, pmin)


def _hatch_gaps(ax, gaps, t):
    """Grey hatching over gaps that were filled by interpolation; no
    significance is computed there."""
    if not gaps:
        return
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    for a, b in gaps:
        ax.axvspan(a - dt / 2, b + dt / 2, facecolor="0.85", edgecolor="0.45", hatch="///",
                   lw=0, alpha=0.6, zorder=3)


def _fmt_period(v):
    """Two decimals (as in the paper), or 4 significant digits for small periods."""
    v = float(v)
    return f"{v:.2f}" if abs(v) >= 0.1 else f"{v:.4g}"


def plot_series(results, names=None, units="", time_label="Time (Year)",
                period_label="Periodicity (Year)", period_unit="yr", cmap="viridis",
                colors=None, fname=None, style=None):
    """Wavelet power spectrum and global wavelet spectrum (GWS), one row
    per series, in the layout of Figure 1 of the source study.

    results : one result of analyze_series, or a list of them.
    Left: log2(power / variance) with the 95 % contour (thick black) and
    the cone of influence (pale area). Right: GWS (solid) with its 95 %
    level (dashed). Peak labels in bold exceed the 95 % level at their
    own scale; an asterisk marks peaks that stay significant after the
    family-wise test (maximum of the standardized log spectrum over scales).
    style : matplotlib rc settings (default PAPER_STYLE).
    """
    if isinstance(results, dict):
        results = [results]
    n = len(results)
    names = names or [f"Series {i + 1}" for i in range(n)]
    colors = colors or SERIES_COLORS
    with mpl.rc_context(PAPER_STYLE if style is None else style):
        fig = Figure(figsize=(11.5, 3.9 * n))
        gs = fig.add_gridspec(n, 3, width_ratios=[1, 0.025, 0.33], wspace=0.17, hspace=0.38)
        vmax = 6
        levels = np.arange(-4, vmax + 0.01, 0.5)
        norm = mpl.colors.Normalize(-4, vmax)
        cm = mpl.colormaps[cmap]
        for row, (res, name) in enumerate(zip(results, names)):
            o, t = res["wt"], res["t"]
            per = o["period"]
            pmin = per[0]
            ptop = _axis_top(per)
            col = colors[row % len(colors)]
            ax = fig.add_subplot(gs[row, 0])
            P = np.clip(np.log2(o["power"] / o["sigma2"]), -4, vmax)
            ax.contourf(t, per, P, levels=levels, cmap=cm, norm=norm)
            ax.contour(t, per, o["sig95"], [1], colors="k", linewidths=1.6)
            _hatch_gaps(ax, res.get("input_report", {}).get("gaps", []), t)
            ax.fill_between(t, o["coi"], ptop, color="w", alpha=0.55, lw=0)
            ax.plot(t, o["coi"], c="0.15", lw=1)
            _period_ticks(ax, pmin, ptop)
            ax.set_xlim(t[0], t[-1])
            ax.set_ylabel(period_label)
            ax.set_xlabel(time_label)
            lab = f"({'abcdefghij'[row]}) " if n > 1 else ""
            ax.set_title(f"{lab}{name} Wavelet Power Spectrum")
            cax = fig.add_subplot(gs[row, 1])
            cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax,
                              ticks=np.arange(-4, vmax + 0.01, 2))
            cb.ax.tick_params(labelsize=9)
            ga = fig.add_subplot(gs[row, 2])
            g, lv = res["gws"], res["gws_level"]
            ga.plot(g, per, c=col, lw=1.4)
            ga.plot(lv, per, c=col, ls="--", lw=1)
            _period_ticks(ga, pmin, ptop)
            ga.set_yticklabels([])
            gmax = np.nanmax(g)
            ga.set_xlim(0, 1.45 * gmax)
            ga.set_xlabel(f"Power ({units})" if units else "Power")
            ga.set_title(f"GWS of {name}")
            for p in res["peaks"]:
                i = int(np.argmin(np.abs(per - p["period"])))
                star = "*" if p.get("significant_familywise") else ""
                x0 = max(g[i], lv[i]) if np.isfinite(lv[i]) else g[i]
                ga.annotate(f"{_fmt_period(p['period'])} {period_unit}{star}".strip(),
                            xy=(g[i], per[i]), xytext=(x0 + 0.07 * gmax, per[i]),
                            fontsize=9, va="center", arrowprops=dict(arrowstyle="-", lw=0.6),
                            fontweight="bold" if p["significant"] else "normal")
        if fname:
            fig.savefig(fname, bbox_inches="tight")
    return fig


def plot_pair(res, names=("x", "y"), time_label="Time (Year)", period_label="Periodicity (Year)",
              arrow_step=(48, 6), fname=None, style=None, cmap="viridis"):
    """Cross-wavelet power and wavelet coherence. Phase arrows are drawn
    only where the coherence is significant and outside the cone of
    influence. Arrows follow Grinsted et al. (2004): right = in phase,
    left = anti-phase, down = x leads y by 90 degrees, up = y leads x by
    90 degrees."""
    with mpl.rc_context(PAPER_STYLE if style is None else style):
        return _plot_pair(res, names, time_label, period_label, arrow_step, fname, cmap)


def _plot_pair(res, names, time_label, period_label, arrow_step, fname, cmap="viridis"):
    c, xw, t = res["wtc"], res["xwt"], res["t"]
    per = c["period"]
    ptop = _axis_top(per)
    fig = Figure(figsize=(10, 7.5))
    axs = fig.subplots(2, 1, sharex=True)
    ax = axs[0]
    P = np.log2(np.abs(xw["Wxy"]))
    cf = ax.contourf(t, per, P, levels=20, cmap=cmap)
    ax.contour(t, per, xw["sig95"], [1], colors="k", linewidths=1.2)
    gaps = [g for k in ("x", "y") for g in res.get("input_report", {}).get(k, {}).get("gaps", [])]
    _hatch_gaps(ax, gaps, t)
    ax.fill_between(t, xw["coi"], ptop, color="w", alpha=0.55, lw=0)
    ax.plot(t, xw["coi"], c="0.15", lw=1)
    _period_ticks(ax, per[0], ptop)
    ax.set_ylabel(period_label)
    ax.set_title(f"Cross-wavelet transform: {names[0]} and {names[1]}")
    fig.colorbar(cf, ax=ax, label="log$_2$|W$_{xy}$|")
    ax = axs[1]
    cf = ax.contourf(t, per, c["Rsq"], levels=np.linspace(0, 1, 11), cmap=cmap)
    if "sig95" in c:
        ax.contour(t, per, c["sig95"], [1], colors="k", linewidths=1.2)
    _hatch_gaps(ax, gaps, t)
    ax.fill_between(t, c["coi"], ptop, color="w", alpha=0.55, lw=0)
    ax.plot(t, c["coi"], c="0.15", lw=1)
    ph = np.angle(c["Wxy"])
    it = np.arange(0, len(t), arrow_step[0])
    ip = np.arange(0, len(per), arrow_step[1])
    T, Pp = np.meshgrid(t[it], per[ip])
    m = res["phase_mask"][np.ix_(ip, it)]
    a = ph[np.ix_(ip, it)]
    # Grinsted et al. (2004) convention: right = in phase, left = anti-phase,
    # down = x leads y by 90 degrees, up = y leads x by 90 degrees
    ax.quiver(T[m], Pp[m], np.cos(a[m]), -np.sin(a[m]), pivot="mid", scale=40, width=0.003)
    _period_ticks(ax, per[0], ptop)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(time_label)
    ax.set_ylabel(period_label)
    ax.set_title(f"Wavelet coherence: {names[0]} and {names[1]}")
    fig.colorbar(cf, ax=ax, label="R$^2$")
    if fname:
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig
