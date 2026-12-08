"""High-level analysis for any evenly sampled series.

analyze_series : wavelet power spectrum, global spectrum, peaks and
                 significant intervals of one series.
analyze_pair   : cross-wavelet transform, wavelet coherence and phase
                 statistics of two series.
save_tables    : write the result tables to CSV and JSON.
"""

import json

import numpy as np
import pandas as pd

from . import core
from .significance import gws_montecarlo, familywise_minp

__all__ = ["prepare_series", "common_span", "default_scales", "gws_peaks",
           "significant_intervals", "circular_stats", "analyze_series",
           "analyze_pair", "save_tables"]

DEFAULT_BANDS = [(0.5, 1.25), (1.25, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)]


# ---------------------------------------------------------------- input
def prepare_series(t, y, max_gap=None):
    """Check the time axis, keep the series' own span and fill interior gaps.

    t : times (e.g. decimal years), evenly spaced.
    y : values; NaN marks a missing value.
    max_gap : longest run of missing values (in samples) that may be
              filled; a longer run raises ValueError. None = no limit.

    Missing values before the first and after the last finite value are
    not filled: the series is cut to its own span (so a series that starts
    later than the file is analyzed from its own start). Missing values
    inside the span are filled by linear interpolation (in the sample index,
    like the Monte Carlo surrogates) and reported.

    Returns (t, y_filled, report), both cut to the series' span.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.shape != y.shape or t.ndim != 1:
        raise ValueError("t and y must be 1-D arrays of the same length")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing")
    d = np.diff(t)
    dt = float(np.median(d))
    if np.max(np.abs(d - dt)) > 0.1 * dt or \
            np.max(np.abs(t - (t[0] + dt * np.arange(len(t))))) > 0.5 * dt:
        raise ValueError("t is not evenly spaced; resample the series first")
    ok = np.isfinite(y)
    if ok.sum() < 4:
        raise ValueError("the series has fewer than 4 finite values")
    i0, i1 = np.flatnonzero(ok)[[0, -1]]
    n_lead, n_trail = int(i0), int(len(y) - 1 - i1)
    t = t[i0:i1 + 1]
    y = y[i0:i1 + 1]
    miss = ~np.isfinite(y)
    runs = []
    i = 0
    while i < len(y):
        if miss[i]:
            j = i
            while j + 1 < len(y) and miss[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    longest = max([b - a + 1 for a, b in runs], default=0)
    if max_gap is not None and longest > max_gap:
        raise ValueError(f"a gap of {longest} samples is longer than max_gap={max_gap}")
    filled = miss.copy()
    yf = y.copy()
    if miss.any():
        # linear in the sample index, as the transform treats the samples as
        # evenly spaced; the Monte Carlo surrogates are filled the same way
        # (identical to filling in t when t is exactly regular)
        idx = np.arange(len(y))
        yf[miss] = np.interp(idx[miss], idx[~miss], y[~miss])
    report = dict(n=int(len(y)), dt=dt, start=float(t[0]), end=float(t[-1]),
                  n_missing=int(miss.sum()), fraction_missing=float(miss.mean()),
                  n_gaps=len(runs), longest_gap=int(longest),
                  gaps=[(float(t[a]), float(t[b])) for a, b in runs],
                  cut_before_start=n_lead, cut_after_end=n_trail)
    report["_filled"] = filled            # boolean mask, removed before saving
    return t, yf, report


def common_span(t, x, y):
    """Indices [i0, i1] of the period in which both series have data: from
    the first time at which both have a value to the last such time. Gaps
    inside this period (in either series) are filled later."""
    fx, fy = np.flatnonzero(np.isfinite(x)), np.flatnonzero(np.isfinite(y))
    if len(fx) == 0 or len(fy) == 0:
        raise ValueError("a series has no finite values")
    both = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if len(both) < 4:
        raise ValueError("the two series do not overlap in time")
    i0, i1 = both[0], both[-1]
    if i1 - i0 + 1 < 4:
        raise ValueError("the two series do not overlap in time")
    return int(i0), int(i1)


def _min_surrogates(siglvl=0.95):
    return int(np.ceil(1.0 / (1.0 - siglvl)))


def _check_count(value, name, siglvl=0.95):
    nmin = _min_surrogates(siglvl)
    if value is None or int(value) < nmin:
        raise ValueError(f"{name} must be at least {nmin} for a {100 * siglvl:g} % level "
                         f"(1000 or more is recommended); got {value}")


def _check_ar1(g, name):
    if not np.isfinite(g) or abs(g) >= 1:
        raise ValueError(f"the lag-1 autocorrelation of {name} is {g:.5f}; the AR(1) red-noise "
                         "test needs a value between -1 and 1. The series is too smooth for "
                         "this test (for example a pure sine or a strong trend): remove the "
                         "trend, or use data with noise or a coarser time step.")


def _check_dt(dt, dt_axis):
    """dt from the time axis; a dt given by hand must agree with it."""
    if dt is None:
        return dt_axis
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0 or abs(dt - dt_axis) > 1e-3 * dt_axis:
        raise ValueError(f"dt = {dt:g} does not match the step of the time axis ({dt_axis:.6g}); "
                         "leave dt empty to take it from the time axis")
    return dt_axis


def _check_scales(dj, J1, pair=False):
    if not np.isfinite(dj) or dj <= 0:
        raise ValueError("the scale step dj must be positive")
    if pair and dj > 0.5:
        raise ValueError("coherence needs at least 2 scales per octave (dj <= 0.5) for the "
                         "scale smoothing of Grinsted et al. (2004); 12 is usual")
    if J1 is None or int(J1) < 1:
        raise ValueError("the chosen smallest scale and largest period give only one scale; "
                         "widen the period range or use more scales per octave")


def _check_coi(period, coi, name):
    if not (period <= np.max(coi)).any():
        raise ValueError(f"all requested periods of {name} ({period.min():.4g} to "
                         f"{period.max():.4g}) lie inside the cone of influence; the longest "
                         f"usable period of this record is about {np.max(coi):.4g}. Lower the "
                         "smallest scale or the largest period.")


def default_scales(n, dt, s0=None, dj=1 / 12, max_period=None, mother="MORLET"):
    """Smallest scale s0 (default 2*dt) and number of scales J1.

    max_period : largest Fourier period wanted (default: one third of the
    record length). The period-to-scale factor of the chosen mother wavelet
    is used (Morlet 1.033, Paul m=4 1.396, DOG m=2 3.974).
    """
    s0 = 2 * dt if s0 is None else s0
    if max_period is None:
        max_period = n * dt / 3.0
    ff = core.fourier_factor(mother)
    J1 = int(round(np.log2(max_period / ff / s0) / dj))
    return s0, J1


# ---------------------------------------------------------------- peaks
def gws_peaks(gws, period, level, frac=0.08, pmin=0.8):
    """Peaks of the global wavelet spectrum (one rule for every series).

    A peak is a scale whose value is larger than both neighbours, at
    least `frac` times the spectrum maximum, and with period >= pmin
    (in the units of t). The defaults (8 %, 0.8) are those of Figure 1
    of the source study; set pmin=None to keep all periods.
    Each peak is reported with its ratio to the significance level.
    """
    g = np.asarray(gws, float)
    m = np.nanmax(g)
    pmin = -np.inf if pmin is None else pmin
    out = []
    for i in range(1, len(g) - 1):
        if (np.isfinite(g[i]) and np.isfinite(g[i - 1]) and np.isfinite(g[i + 1])
                and g[i] > g[i - 1] and g[i] > g[i + 1]
                and g[i] >= frac * m and period[i] >= pmin):
            r = float(g[i] / level[i]) if np.isfinite(level[i]) else np.nan
            out.append(dict(period=float(period[i]), power=float(g[i]),
                            level95=float(level[i]), ratio=r,
                            significant=bool(r > 1)))
    return out


# ------------------------------------------------------------ intervals
def default_bands(period):
    """Period bands for the tables: the fixed bands 0.5-64 (DEFAULT_BANDS),
    extended by octaves below and above when the analysed periods reach
    further, so no analysed period is left out of the tables."""
    pmin, pmax = float(np.min(period)), float(np.max(period))
    bands = list(DEFAULT_BANDS)
    lo = bands[0][0]
    while pmin < lo * (1 - 1e-9):
        bands.insert(0, (lo / 2, lo))
        lo /= 2
    hi = bands[-1][1]
    while pmax >= hi * (1 - 1e-9):
        bands.append((hi, hi * 2))
        hi *= 2
    return bands


def significant_intervals(t, period, sig, coi, bands=None, min_duration=1.0, gap=1.0,
                          exclude=None):
    """Time intervals in which any scale of a period band is significant
    (sig > 1) and outside the cone of influence.

    Runs closer than `gap` are merged unless excluded samples lie between
    them (so an interval never spans missing data); runs shorter than `min_duration`
    are dropped (both in the units of t). The duration of a run of k samples
    is k * dt. exclude: boolean array over time (e.g. gap-filled samples)
    that are never counted as significant.
    This is a point-wise test without correction for multiple testing.
    """
    bands = default_bands(period) if bands is None else bands
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    ins = period[:, None] <= coi[None, :]
    s = (np.nan_to_num(sig) > 1) & ins
    ex = None
    if exclude is not None:
        ex = np.asarray(exclude, bool)
        s = s & ~ex[None, :]          # runs are never merged across excluded samples
    rows = []
    for lo, hi in bands:
        b = (period >= lo) & (period < hi)
        if not b.any():
            continue
        f = s[b].any(axis=0)
        runs = []
        i = 0
        while i < len(f):
            if f[i]:
                j = i
                while j + 1 < len(f) and f[j + 1]:
                    j += 1
                runs.append([t[i], t[j]])
                i = j + 1
            else:
                i += 1
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= gap and not (
                    ex is not None and ex[(t > merged[-1][1]) & (t < r[0])].any()):
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        for a, z in merged:
            dur = z - a + dt
            if dur >= min_duration - 1e-6 * dt:
                rows.append(dict(band=f"{lo:g}-{hi:g}", start=float(a), end=float(z),
                                 duration=float(dur)))
    return rows


# ----------------------------------------------------------------- phase
def circular_stats(angles):
    """Circular mean and circular standard deviation (degrees) and the
    mean resultant length R (Zar 1999)."""
    a = np.asarray(angles, float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0, mean_deg=np.nan, sd_deg=np.nan, R=np.nan)
    z = np.mean(np.exp(1j * a))
    R = min(float(np.abs(z)), 1.0)
    sd = np.degrees(np.sqrt(-2 * np.log(R))) if R > 0 else np.inf
    return dict(n=int(a.size), mean_deg=float(np.degrees(np.angle(z))),
                sd_deg=float(sd), R=R)


# ------------------------------------------------------------- analyses
def analyze_series(t, y, dt=None, dj=1 / 12, s0=None, J1=None, max_period=None,
                   pad=1, mother="MORLET", ar1=None, siglvl=0.95,
                   gws_test="montecarlo", nsim=1000, coi_aware=True,
                   peak_frac=0.08, peak_pmin=0.8, bands=None,
                   min_duration=1.0, gap=1.0, max_gap=None, seed=None):
    """Wavelet power spectrum and global spectrum of one series.

    gws_test : "montecarlo" (default; AR(1) surrogates, nsim of them) or
               "analytic" (chi-square test of Torrence and Compo 1998).
    The 2-D significance (sig95) is always the analytic red-noise test,
    as in Torrence and Compo (1998).
    """
    t, yf, rep = prepare_series(t, y, max_gap)
    filled = rep.pop("_filled")
    dt = _check_dt(dt, rep["dt"])
    if s0 is None or J1 is None:
        s0d, J1d = default_scales(len(yf), dt, s0, dj, max_period, mother)
        s0 = s0d if s0 is None else s0
        J1 = J1d if J1 is None else J1
    _check_scales(dj, J1)
    if ar1 is None:
        ar1 = core.ar1nv(yf, filled)[0]       # observed samples only
    _check_ar1(ar1, "the series")
    if gws_test == "montecarlo":
        _check_count(nsim, "the number of surrogates (nsim)", siglvl)
    o = core.wt(yf, dt, pad=pad, dj=dj, s0=s0, J1=J1, mother=mother, ar1=ar1, siglvl=siglvl)
    _check_coi(o["period"], o["coi"], "the series")
    sigma2 = o["sigma2"]
    gws, level_an = core.global_spectrum(o["power"], o["period"], o["scale"], o["coi"],
                                         dt, sigma2, ar1, dj, mother, coi_aware, siglvl)
    if gws_test == "montecarlo":
        rng = np.random.default_rng(seed)
        level, null = gws_montecarlo(yf, dt, o["period"], o["coi"], pad, dj, s0, J1, mother,
                                     ar1, nsim, siglvl, coi_aware, rng, return_null=True,
                                     filled=filled)
        p_scale, p_fw, sig_fw = familywise_minp(null, gws, 1 - siglvl)
    elif gws_test == "analytic":
        level = level_an
        p_scale, p_fw, sig_fw = None, None, None
    else:
        raise ValueError("gws_test must be 'montecarlo' or 'analytic'")
    peaks = gws_peaks(gws, o["period"], level, peak_frac, peak_pmin)
    for pk in peaks:
        i = int(np.argmin(np.abs(o["period"] - pk["period"])))
        pk["p_scale"] = None if p_scale is None else float(p_scale[i])
        pk["significant_familywise"] = None if sig_fw is None else bool(sig_fw[i])
        # samples behind the global spectrum at this period (outside the cone
        # of influence when coi_aware, else all), and of those the observed ones
        out_coi = o["period"][i] <= o["coi"]
        used = out_coi if coi_aware else np.ones(len(o["coi"]), bool)
        pk["n_outside_coi"] = int(out_coi.sum())     # always the cone-of-influence count
        pk["n_averaged"] = int(used.sum())           # samples in the global-spectrum mean
        pk["n_valid"] = int((used & ~filled).sum())  # of those, observed (not filled)
    iv = significant_intervals(t, o["period"], o["sig95"], o["coi"], bands, min_duration, gap,
                               exclude=filled)
    if filled.any():
        # no significance is shown inside filled gaps (figures and saved arrays)
        o["sig95"] = np.where(filled[None, :], np.nan, o["sig95"])
    return dict(t=t, y=yf, input_report=rep, wt=o, gws=gws, gws_level=level,
                gws_level_analytic=level_an, gws_test=gws_test, peaks=peaks,
                gws_p_scale=p_scale, gws_familywise_critical_z=p_fw,
                gws_significant_familywise=sig_fw,
                intervals=iv,
                settings=dict(dt=dt, dj=dj, s0=s0, J1=int(J1), pad=pad, mother=mother,
                              ar1=float(ar1), siglvl=siglvl, gws_test=gws_test,
                              nsim=nsim if gws_test == "montecarlo" else None,
                              coi_aware=coi_aware, peak_frac=peak_frac,
                              peak_pmin=peak_pmin, seed=seed))


def analyze_pair(t, x, y, dt=None, dj=1 / 12, s0=None, J1=None, max_period=None,
                 pad=1, mother="MORLET", mccount=1000, bands=None,
                 min_duration=1.0, gap=1.0, max_gap=None, seed=None, null_length="data"):
    """Cross-wavelet transform and wavelet coherence of x and y.

    null_length : length of the AR(1) surrogate pairs of the coherence test.
    "data" (default): as long as the analysed record, with the same gaps
    filled in the same way; calibrated at all periods. "grinsted": 6 times
    the largest scale, as in Grinsted et al. (2004) and their MATLAB code;
    somewhat liberal at periods above about n dt / 6 (use it to reproduce
    results of that code).

    Both series are cut to the period in which both have data (from the
    later start to the earlier end); gaps inside it are filled and reported.
    Phase is the angle of X * conj(Y) (Grinsted et al. 2004): a positive
    angle means x leads y. Phase statistics use only points where the
    coherence is significant (95 %) and outside the cone of influence.
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not (t.ndim == x.ndim == y.ndim == 1 and len(t) == len(x) == len(y)):
        raise ValueError(f"t, x and y must be 1-D and of the same length "
                         f"(got {len(t)}, {len(x)} and {len(y)})")
    i0, i1 = common_span(t, x, y)
    tc = t[i0:i1 + 1]
    t, xf, rx = prepare_series(tc, x[i0:i1 + 1], max_gap)
    ty, yf, ry = prepare_series(tc, y[i0:i1 + 1], max_gap)
    if len(t) != len(ty) or not np.allclose(t, ty):
        raise RuntimeError("internal error: the two series are not aligned")
    fx, fy = rx.pop("_filled"), ry.pop("_filled")
    filled = fx | fy
    dt = _check_dt(dt, rx["dt"])
    if s0 is None or J1 is None:
        s0d, J1d = default_scales(len(xf), dt, s0, dj, max_period, mother)
        s0 = s0d if s0 is None else s0
        J1 = J1d if J1 is None else J1
    if str(mother).upper() == "DOG":
        raise ValueError("coherence needs a complex wavelet: choose Morlet or Paul (DOG is real "
                         "and would hide coherence between series that are out of phase)")
    _check_scales(dj, J1, pair=True)
    _check_count(mccount, "the number of surrogate pairs (mccount)")
    null_length = str(null_length).lower()
    if null_length not in ("data", "grinsted"):
        raise ValueError(f'null_length must be "data" or "grinsted" (got {null_length!r})')
    ar = [core.ar1nv(xf, fx)[0], core.ar1nv(yf, fy)[0]]     # observed samples only
    _check_ar1(ar[0], "series 1")
    _check_ar1(ar[1], "series 2")
    _, per0, _, coi0 = core.wavelet(xf, dt, pad, dj, s0, J1, mother)
    _check_coi(per0, coi0, "the common period")
    rng = np.random.default_rng(seed)
    c = core.wtc(xf, yf, dt, pad=pad, dj=dj, s0=s0, J1=J1, mother=mother,
                 mccount=mccount, ar1=ar, rng=rng,
                 null_length="data" if null_length == "data" else None,
                 filled=(fx, fy) if null_length == "data" else None)
    # the same AR(1) coefficients (from observed samples) as the coherence
    xw = core.xwt(xf, yf, dt, pad=pad, dj=dj, s0=s0, J1=J1, mother=mother, ar1=ar)
    per, coi = c["period"], c["coi"]
    # points used for the band statistics: outside the cone of influence and
    # not inside a gap that was filled by interpolation
    ins = (per[:, None] <= coi[None, :]) & ~filled[None, :]
    # gap-filled samples (in either series) are never counted as significant:
    # interpolated straight segments in both series create spurious coherence
    sigmask = (np.nan_to_num(c["sig95"]) > 1) & ins & ~filled[None, :]
    ph = np.angle(c["Wxy"])
    # a real wavelet (DOG) has no phase: no phase statistics and no arrows
    has_phase = str(mother).upper() != "DOG"
    phase_mask = sigmask if has_phase else np.zeros_like(sigmask)
    bands = default_bands(per) if bands is None else bands
    rows = []
    for lo, hi in bands:
        b = (per >= lo) & (per < hi)
        if not b.any():
            continue
        nin = int(ins[b].sum())
        cs = circular_stats(ph[b][sigmask[b]] if has_phase else [])
        rows.append(dict(band=f"{lo:g}-{hi:g}",
                         mean_Rsq=float(c["Rsq"][b][ins[b]].mean()) if nin else np.nan,
                         fraction_significant=float(sigmask[b].sum() / nin) if nin else np.nan,
                         n_significant=int(sigmask[b].sum()), phase_mean_deg=cs["mean_deg"],
                         phase_sd_deg=cs["sd_deg"], phase_R=cs["R"]))
    iv = significant_intervals(t, per, c["sig95"], coi, bands, min_duration, gap,
                                exclude=filled)
    if filled.any():
        c["sig95"] = np.where(filled[None, :], np.nan, c["sig95"])
        xw["sig95"] = np.where(filled[None, :], np.nan, xw["sig95"])
    return dict(t=t, x=xf, y=yf, input_report=dict(x=rx, y=ry), wtc=c, xwt=xw,
                phase_mask=phase_mask, phase_table=rows, intervals=iv, has_phase=has_phase,
                settings=dict(dt=dt, dj=dj, s0=s0, J1=int(J1), pad=pad, mother=mother,
                              mccount=mccount, ar1=[float(a) for a in c["ar1"]],
                              seed=seed, null_length=null_length))


# ---------------------------------------------------------------- output
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_tables(result, prefix):
    """Write the tables of analyze_series / analyze_pair.

    Files: <prefix>_summary.json (settings, input report, tables) and one
    CSV per table (_peaks, _intervals, _gws or _phase).
    Returns the list of files written.
    """
    files = []
    summ = dict(settings=result["settings"], input_report=result["input_report"],
                intervals=result["intervals"])
    pd.DataFrame(result["intervals"], columns=["band", "start", "end", "duration"]).to_csv(
        prefix + "_intervals.csv", index=False)
    files.append(prefix + "_intervals.csv")
    if "wt" in result:
        summ["peaks"] = result["peaks"]
        summ["familywise_critical_z"] = result["gws_familywise_critical_z"]
        pd.DataFrame(result["peaks"], columns=["period", "power", "level95", "ratio",
                                               "significant", "p_scale",
                                               "significant_familywise", "n_valid",
                                               "n_averaged", "n_outside_coi"]).to_csv(
            prefix + "_peaks.csv", index=False)
        o = result["wt"]
        nsc = len(o["period"])
        pfw = result["gws_p_scale"]
        sfw = result["gws_significant_familywise"]
        pd.DataFrame(dict(period=o["period"], scale=o["scale"], gws=result["gws"],
                          level95=result["gws_level"],
                          level95_analytic=result["gws_level_analytic"],
                          p_scale=pfw if pfw is not None else [np.nan] * nsc,
                          significant_familywise=sfw if sfw is not None else [None] * nsc)
                     ).to_csv(prefix + "_gws.csv", index=False)
        files += [prefix + "_peaks.csv", prefix + "_gws.csv"]
    else:
        summ["phase_table"] = result["phase_table"]
        pd.DataFrame(result["phase_table"]).to_csv(prefix + "_phase.csv", index=False)
        files.append(prefix + "_phase.csv")
    with open(prefix + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean(summ), f, indent=1)
    files.append(prefix + "_summary.json")
    return files
