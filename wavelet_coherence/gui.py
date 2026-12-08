"""Desktop window for the wavelet package.

Start with:  python -m wavelet_coherence.gui
or double-click Start_Wavelet_GUI.bat in the repository folder.
"""

import json
import os
import queue
import re
import sys
import threading
import time
import traceback

import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, colorchooser
import tkinter.font as tkfont

import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import __version__
from .analysis import analyze_series, analyze_pair, save_tables
from .plots import plot_series, plot_pair, PAPER_STYLE

SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".wavelet_coherence_gui.json")


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ data
_DEC_COMMA = re.compile(r"^\s*-?\d+,\d+\s*$")


_EXCEL_READERS = {".xls": ("xlrd", (2, 0, 1)), ".xlsx": ("openpyxl", (3, 0, 0))}


def _check_excel_reader(ext):
    """Raise a clear ImportError when the package that reads this Excel
    format is missing or older than the version in requirements.txt."""
    import importlib
    from ._deps import min_version
    name = _EXCEL_READERS[ext][0]
    need = min_version(name)
    spec = name + ">=" + ".".join(map(str, need))
    fix = f'python -m pip install "{spec}"'
    try:
        mod = importlib.import_module(name)
    except ImportError:
        raise ImportError(f"reading {ext} files needs {spec}, which is not installed: {fix}") from None
    ver = getattr(mod, "__version__", "0")
    have = tuple(int(x) for x in re.findall(r"\d+", ver)[:3])
    if have + (0,) * (3 - len(have)) < need:
        raise ImportError(f"reading {ext} files needs {spec} (installed: {ver}): {fix}")


def read_table(path):
    """Read a .csv, .txt or .xlsx file into a DataFrame (first row = names).

    The separator is detected. Files aligned with several spaces are read
    with any whitespace as separator. Numbers written with a decimal comma
    (e.g. 12,5 with ';' as separator) are read as numbers. Column names are
    always text."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        _check_excel_reader(ext)
        # name the reader: pandas 3 would otherwise pick python-calamine for .xls
        df = pd.read_excel(path, engine=_EXCEL_READERS[ext][0])
    else:
        try:
            df = pd.read_csv(path, sep=None, engine="python")
            bad = (isinstance(df.index, pd.MultiIndex) or not isinstance(df.index, pd.RangeIndex)
                   or (len(df.columns) > 1 and df.iloc[:, 0].isna().all()))
        except Exception:
            df, bad = None, True
        if bad:
            df = pd.read_csv(path, sep=r"\s+", engine="python")
        obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]  # text (pandas 2 and 3)
        if obj and any(df[c].astype(str).str.match(_DEC_COMMA).mean() > 0.2 for c in obj):
            sep = ";" if ";" in open(path, encoding="utf-8", errors="ignore").readline() else None
            df = pd.read_csv(path, sep=sep, engine="python", decimal=",")
    df.columns = [str(c).strip() for c in df.columns]
    return df


MONTH_DAYS = (25, 35)   # spacing (days) accepted for one value per month


def time_axis(col):
    """Convert a time column to numbers.

    Numbers are used as they are. Dates become decimal years; monthly
    dates (one value per month) become year + (month - 1) / 12 exactly.
    Returns (t, description).
    """
    if pd.api.types.is_numeric_dtype(col):
        return col.to_numpy(float), "numbers as given"
    d = pd.to_datetime(col, errors="coerce", utc=True)   # 'Z' or '+02:00' -> UTC
    d = d.dt.tz_localize(None)
    if d.isna().all():
        raise ValueError("the time column is neither numbers nor dates")
    if d.isna().any():
        raise ValueError(f"{int(d.isna().sum())} time values could not be read as dates")
    months = d.dt.year * 12 + d.dt.month
    if months.is_unique and (np.diff(months.to_numpy()) == 1).all():
        # one value per month is mapped to an exact monthly grid only when the
        # dates really are about a month apart (e.g. monthly means stamped on a
        # fixed day); scattered dates that merely fall in consecutive months
        # would otherwise be analysed as if they were evenly spaced
        gap_days = np.diff(d.to_numpy().astype("datetime64[s]").astype(np.int64)) / 86400.0
        if len(gap_days) and (gap_days.min() < MONTH_DAYS[0] or gap_days.max() > MONTH_DAYS[1]):
            raise ValueError(
                f"the dates fall in consecutive months but are {gap_days.min():.0f} to "
                f"{gap_days.max():.0f} days apart, so they are not evenly spaced. If they are "
                "monthly means, give them one fixed day of the month (e.g. the 1st or the 15th); "
                "otherwise resample the series to an even time step first")
        return (d.dt.year + (d.dt.month - 1) / 12).to_numpy(float), "monthly dates -> decimal years"
    # elapsed time from the first date in years of 365.25 days: equal date steps
    # give exactly equal time steps (calendar-year fractions would not, because of
    # leap years); the time of day is kept
    d0 = d.iloc[0]
    y0 = d0.year + (d0 - pd.Timestamp(year=d0.year, month=1, day=1)).total_seconds() / (
        (366.0 if d0.is_leap_year else 365.0) * 86400.0)
    el = (d - d0).dt.total_seconds().to_numpy(float) / (365.25 * 86400.0)
    return y0 + el, "dates -> decimal years (years of 365.25 days)"


def column_values(df, name, missing):
    """Numbers of one column; empty cells and the missing-value code become
    NaN. Text that is not a number stops the run (it is never interpolated)."""
    col = df[name]
    v = np.array(pd.to_numeric(col, errors="coerce"), dtype=float)  # writable copy
    txt = col.astype(str).str.strip()
    bad = np.isnan(v) & col.notna().to_numpy() & (txt != "").to_numpy() & \
        ~txt.str.lower().isin(["nan", "na", "n/a", "-", ""]).to_numpy()
    if bad.any():
        ex = ", ".join(repr(s) for s in txt[bad].unique()[:3])
        raise ValueError(f"column '{name}' has {int(bad.sum())} values that are not numbers "
                         f"(e.g. {ex}); fix the file or the decimal separator")
    if missing not in (None, ""):
        v[v == float(missing)] = np.nan
    return v


def check_file(df, tcol, cols, missing):
    """Short text report on the chosen columns."""
    lines = [f"Rows: {len(df)}"]
    t, how = time_axis(df[tcol])
    d = np.diff(t)
    lines.append(f"Time column '{tcol}': {how}; from {t[0]:.4g} to {t[-1]:.4g}")
    if len(d):
        lines.append(f"Time step: median {np.median(d):.6g}, min {d.min():.6g}, max {d.max():.6g}")
        if not (d > 0).all():
            lines.append("WARNING: time is not strictly increasing")
        else:
            md = float(np.median(d))
            drift = np.max(np.abs(t - (t[0] + md * np.arange(len(t)))))
            if np.max(np.abs(d - md)) > 0.1 * md or drift > 0.5 * md:
                lines.append("WARNING: time step is not even (the run will stop); resample the "
                             "data first" + (f" - the times drift by up to {drift / md:.2f} steps"
                                             if drift > 0.5 * md else ""))
    for c in cols:
        v = column_values(df, c, missing)
        n_miss = int(np.isnan(v).sum())
        lines.append(f"'{c}': {len(v) - n_miss} values, {n_miss} missing"
                     + (f", mean {np.nanmean(v):.4g}" if n_miss < len(v) else ""))
    return "\n".join(lines)


COLORMAPS = ["viridis", "cividis", "plasma", "magma", "inferno", "gray", "RdBu_r",
             "twilight", "turbo", "jet"]


def figure_cmap(p):
    """Colour map name from the settings (with "_r" when reversed)."""
    name = str(p.get("cmap") or "viridis")
    if p.get("cmap_reverse"):
        name = name[:-2] if name.endswith("_r") else name + "_r"
    if name not in matplotlib.colormaps:
        raise ValueError(f"unknown colour map '{name}'")
    return name


# ------------------------------------------------------------------- run
def run_job(p, log=print, progress=lambda f: None, should_stop=lambda: False):
    """Run the analyses described by the settings dict p.

    Keys: file, time_col, col_x, col_y (or ""), missing, mode
    ("single", "pair" or "both"), dj_per_octave, s0, max_period,
    gws_test, nsim, mccount, seed, peak_frac (percent), peak_pmin,
    units, time_label, period_unit, out_dir, name, save_png, save_pdf, save_docx and
    mother ("MORLET", "PAUL" or "DOG"; default MORLET).
    Returns dict with results, figures and the files written.
    """
    def step(msg, f):
        if should_stop():
            raise Cancelled()
        log(msg)
        progress(f)

    t_start = time.time()
    step("Reading file", 0.02)
    df = read_table(p["file"])
    t, how = time_axis(df[p["time_col"]])
    log(f"Time axis: {how}")
    p = dict(p)
    if str(p.get("period_unit", "")).strip().lower() in ("", "auto"):
        # automatic unit: years for dates; no unit for plain numbers
        p["period_unit"] = "yr" if how.startswith(("dates", "monthly")) else ""
        if not how.startswith(("dates", "monthly")):
            if p.get("time_label") in ("", None, DEFAULTS["time_label"]):
                p["time_label"] = "Time"
            if p.get("period_label") in ("", None, DEFAULTS["period_label"]):
                p["period_label"] = "Period"
            log("  time is given as plain numbers: periods are in the same unit; set 'Time unit' "
                "in tab 2 (e.g. days) to label them")
    elif not how.startswith(("dates", "monthly")):
        u = str(p["period_unit"]).strip()
        if p.get("time_label") in ("", None, DEFAULTS["time_label"]):
            p["time_label"] = f"Time ({u})"
        if p.get("period_label") in ("", None, DEFAULTS["period_label"]):
            p["period_label"] = f"Period ({u})"
    elif how.startswith(("dates", "monthly")) and str(p["period_unit"]).strip().lower() not in (
            "yr", "year", "years", "a"):
        log(f"  WARNING: dates are converted to decimal years, so periods are in years; "
            f"the unit '{p['period_unit']}' was replaced by 'yr'")
        p["period_unit"] = "yr"
    missing = p.get("missing")
    x = column_values(df, p["col_x"], missing)
    y = column_values(df, p["col_y"], missing) if p.get("col_y") else None
    common = dict(dj=1.0 / float(p["dj_per_octave"]),
                  s0=float(p["s0"]) if p.get("s0") not in (None, "") else None,
                  max_period=float(p["max_period"]) if p.get("max_period") not in (None, "") else None,
                  mother=str(p.get("mother") or "MORLET").upper())
    seed = _whole(p["seed"], "Random seed") if p.get("seed") not in (None, "") else None
    span = float(np.nanmax(t) - np.nanmin(t))
    # intervals: shortest kept duration and merge gap, in time units
    # (empty = 1, or 2 % of the record when it is shorter than 50 time units)
    auto = min(1.0, span / 50.0)
    common_iv = dict(min_duration=float(p["min_duration"]) if p.get("min_duration") not in (None, "") else auto,
                     gap=float(p["merge_gap"]) if p.get("merge_gap") not in (None, "") else auto)
    sres = dict(gws_test=p["gws_test"], nsim=_whole(p["nsim"], "Surrogates"),
                peak_frac=float(p["peak_frac"]) / 100.0,
                peak_pmin=float(p["peak_pmin"]) if p.get("peak_pmin") not in (None, "") else None)
    import datetime
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(p["out_dir"], f"{safe_name(p['name'])}_{stamp}")
    k = 2
    while os.path.exists(run_dir):
        run_dir = os.path.join(p["out_dir"], f"{safe_name(p['name'])}_{stamp}_{k}")
        k += 1
    os.makedirs(run_dir)
    log(f"Output folder for this run: {run_dir}")
    base = os.path.join(run_dir, safe_name(p["name"]))
    out = dict(series=[], pair=None, figures=[], figure_makers=[], files=[], run_dir=run_dir,
               docx=None, source=os.path.basename(p["file"]), mother=common["mother"],
               unit=p.get("period_unit", ""), warnings=[])
    mode = p["mode"]
    if mode == "both" and y is None:
        mode = "single"
    names = [p["col_x"]] + ([p["col_y"]] if y is not None else [])
    out["names"] = names
    cmap = figure_cmap(p)
    line_colors = [p.get("color_x") or "#B2182B", p.get("color_y") or "#2166AC"]
    if mode in ("single", "both"):
        series = [x] + ([y] if y is not None else [])
        for k, (nm, v) in enumerate(zip(names, series)):
            step(f"Wavelet power spectrum of '{nm}'"
                 + (f" ({sres['nsim']} surrogates)" if sres["gws_test"] == "montecarlo" else ""),
                 0.05 + 0.45 * k / len(series))
            r = analyze_series(t, v, seed=None if seed is None else seed + k, **common, **sres,
                               **common_iv)
            rep = r["input_report"]
            log(f"  span {rep['start']:.2f} to {rep['end']:.2f} ({rep['n']} values); "
                f"{rep['n_missing']} missing values filled in {rep['n_gaps']} gaps "
                f"(longest {rep['longest_gap']}); lag-1 {r['settings']['ar1']:.3f}")
            for pk in r["peaks"]:
                log(f"  peak {pk['period']:.2f}  ratio {pk['ratio']:.2f}"
                    + ("  significant" if pk["significant"] else "")
                    + ("  family-wise" if pk.get("significant_familywise") else ""))
            stem = safe_name(nm)
            if len(names) > 1 and safe_name(names[0]) == safe_name(names[1]):
                stem = f"{stem}_{k + 1}"          # two names that give the same file name
            out["files"] += save_tables(r, f"{base}_{stem}")
            out["series"].append(r)
        def make_power(res=list(out["series"]), nm=names[:len(out["series"])]):
            return plot_series(res, names=nm, units=p.get("units", ""), cmap=cmap,
                               colors=line_colors,
                               period_unit=p.get("period_unit", "yr"),
                               time_label=p.get("time_label", "Time"),
                               period_label=p.get("period_label", "Period"))
        out["figures"].append(("Wavelet power spectrum", make_power()))
        out["figure_makers"].append(make_power)
    if mode in ("pair", "both"):
        if y is None:
            raise ValueError("choose a second column for coherence")
        step(f"Wavelet coherence and cross-wavelet ({p['mccount']} surrogate pairs)", 0.55)
        pr = analyze_pair(t, x, y, mccount=_whole(p["mccount"], "Surrogate pairs"), seed=seed,
                          null_length=p.get("null_length") or "data",
                          **common, **common_iv)
        rx = pr["input_report"]["x"]
        log(f"  common period of both series: {rx['start']:.2f} to {rx['end']:.2f} ({rx['n']} values)")
        for row in pr["phase_table"]:
            ph = ("phase %.1f +- %.1f deg" % (row["phase_mean_deg"], row["phase_sd_deg"])
                  if row["n_significant"] else "no significant area")
            log(f"  band {row['band']}: mean R2 {row['mean_Rsq']:.2f}, "
                f"{100 * row['fraction_significant']:.0f} % significant, {ph}")
        out["files"] += save_tables(pr, f"{base}_{safe_name(names[0])}_{safe_name(names[1])}")
        out["pair"] = pr
        def make_pair(res=pr, nm=tuple(names)):
            return plot_pair(res, names=nm, cmap=cmap, time_label=p.get("time_label", "Time"),
                             period_label=p.get("period_label", "Period"))
        out["figures"].append(("Coherence and cross-wavelet", make_pair()))
        out["figure_makers"].append(make_pair)
    if p.get("save_docx"):
        step("Writing Word tables", 0.93)
        try:
            from .report import write_word_report
            sn = names[:len(out["series"])]
            f = write_word_report(base + "_tables.docx", series=out["series"], names=sn,
                                  pair=out["pair"], pair_names=tuple(names) if out["pair"] else None,
                                  source=os.path.basename(p["file"]),
                                  time_unit=p.get("period_unit", ""))
            out["files"].append(f)
            out["docx"] = f
        except ImportError:
            msg = ("The Word file was not written because the python-docx package is not "
                   "installed. Install it once with:\n\n    python -m pip install python-docx\n\n"
                   "then run again. The CSV tables and figures were saved.")
            log("WARNING: " + msg.splitlines()[0])
            out["warnings"].append(msg)
    step("Saving figures", 0.95)
    for title, fig in out["figures"]:
        stem = base + ("_power" if title.startswith("Wavelet") else "_coherence")
        for ext, flag in (("png", "save_png"), ("pdf", "save_pdf")):
            if p.get(flag):
                with matplotlib.rc_context(PAPER_STYLE):
                    fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
                out["files"].append(f"{stem}.{ext}")
    with open(base + "_settings.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in p.items()}, f, indent=1)
    out["files"].append(base + "_settings.json")
    out["elapsed"] = time.time() - t_start
    progress(1.0)
    log(f"Done in {out['elapsed']:.1f} s. {len(out['files'])} files written to {run_dir}")
    return out


# ------------------------------------------------------- result display
def result_tables(res):
    """Tables shown in the Results tab.

    Returns {name: (columns, rows, tags, raw)}: rows are rounded text for
    display, raw holds the same rows with full-precision numbers (used for
    export); tags[i] is "fw" (family-wise significant), "sig" (significant)
    or "" for row i.
    """
    names = res.get("names") or [f"series {i + 1}" for i in range(len(res["series"]))]
    u = f" ({res['unit']})" if res.get("unit") else ""
    out = {}
    cols = ("Series", "Period" + u, "GWS power", "95 % level", "Ratio", "p (scale)", "Valid samples",
            "Significant")
    rows, tags, raw = [], [], []
    for nm, r in zip(names, res["series"]):
        for pk in r["peaks"]:
            fw = bool(pk.get("significant_familywise"))
            sig = "yes, family-wise *" if fw else ("yes" if pk["significant"] else "no")
            pv = pk.get("p_scale")
            rows.append((nm, _num(pk["period"]), f"{pk['power']:.4g}", f"{pk['level95']:.4g}",
                         f"{pk['ratio']:.2f}", "-" if pv is None else f"{pv:.3f}",
                         str(pk.get("n_valid", "-")), sig))
            raw.append((nm, pk["period"], pk["power"], pk["level95"], pk["ratio"], pv,
                        pk.get("n_valid"), sig))
            tags.append("fw" if fw else ("sig" if pk["significant"] else ""))
    out["Peaks"] = (cols, rows, tags, raw)
    if res.get("pair"):
        cols = ("Band" + u, "Mean R2", "Significant area (%)", "Mean phase (deg)",
                "Phase SD (deg)", "Phase R")
        rows, tags, raw = [], [], []
        for row in res["pair"]["phase_table"]:
            ok = row["n_significant"] > 0 and np.isfinite(row["phase_mean_deg"])
            rows.append((row["band"], f"{row['mean_Rsq']:.2f}",
                         f"{100 * row['fraction_significant']:.0f}",
                         f"{row['phase_mean_deg']:.1f}" if ok else "-",
                         f"{row['phase_sd_deg']:.1f}" if ok else "-",
                         f"{row['phase_R']:.2f}" if ok else "-"))
            raw.append((row["band"], row["mean_Rsq"], 100 * row["fraction_significant"],
                        row["phase_mean_deg"] if ok else None, row["phase_sd_deg"] if ok else None,
                        row["phase_R"] if ok else None))
            tags.append("sig" if row["n_significant"] > 0 else "")
        out["Coherence"] = (cols, rows, tags, raw)
    cols = ("Analysis", "Band" + u, "Start", "End", "Duration" + u)
    rows, raw = [], []
    ivs = [(f"power of {nm}", iv) for nm, r in zip(names, res["series"]) for iv in r.get("intervals", [])]
    if res.get("pair"):
        pn = " and ".join(names[:2])
        ivs += [(f"coherence of {pn}", iv) for iv in res["pair"].get("intervals", [])]
    for lab, iv in ivs:
        rows.append((lab, iv["band"], _num(iv["start"]), _num(iv["end"]), _num(iv["duration"])))
        raw.append((lab, iv["band"], iv["start"], iv["end"], iv["duration"]))
    out["Intervals"] = (cols, rows, [""] * len(rows), raw)
    return out


def _num(v):
    """Display a period or time with 2 decimals, or 4 significant digits when small."""
    v = float(v)
    return f"{v:.2f}" if v == 0 or abs(v) >= 0.1 else f"{v:.4g}"


def _whole(v, label):
    """A whole number given as text ('40', '40.0'); anything else is an error."""
    f = float(v)
    if not np.isfinite(f) or f != int(f):
        raise ValueError(f"{label} must be a whole number (got {v})")
    return int(f)


def safe_name(s):
    """Text usable in a file name (column names such as dB/dt)."""
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", str(s)).strip("._")
    return s or "series"


def run_summary(res):
    """Plain-text summary of a run (shown at the top of the Results tab)."""
    names = res.get("names") or []
    L = [f"File: {res.get('source', '')}      Wavelet: {res.get('mother', 'MORLET').title()}"
         + (f"      Time: {res['elapsed']:.1f} s" if "elapsed" in res else "")]
    for nm, r in zip(names, res["series"]):
        rep, s = r["input_report"], r["settings"]
        npk = sum(pk["significant"] for pk in r["peaks"])
        nfw = sum(bool(pk.get("significant_familywise")) for pk in r["peaks"])
        L.append(f"{nm}: {rep['start']:.2f} to {rep['end']:.2f} ({rep['n']} values, "
                 f"{rep['n_missing']} filled); lag-1 {s['ar1']:.3f}; "
                 f"{len(r['peaks'])} peaks, {npk} significant, {nfw} family-wise")
    if res.get("pair"):
        rx = res["pair"]["input_report"]["x"]
        L.append(f"Coherence of {' and '.join(names[:2])}: common period {rx['start']:.2f} to "
                 f"{rx['end']:.2f} ({rx['n']} values)")
    L.append(f"Output: {res.get('run_dir', '')}")
    return "\n".join(L)


def table_to_text(cols, rows, sep="\t"):
    return "\n".join(sep.join(map(str, r)) for r in [cols] + list(rows))


# ---------------------------------------------------------------- window
DEFAULTS = dict(file="", time_col="", col_x="", col_y="", missing="", mode="both",
                dj_per_octave="12", s0="", max_period="", mother="MORLET", gws_test="montecarlo",
                nsim="1000", mccount="1000", null_length="data", seed="1", peak_frac="8", peak_pmin="",
                units="", time_label="Time (Year)", period_label="Periodicity (Year)", period_unit="",
                cmap="viridis", cmap_reverse=False, color_x="#B2182B", color_y="#2166AC",
                min_duration="", merge_gap="",
                out_dir="", name="wavelet",
                save_png=True, save_pdf=False, save_docx=True)

TIPS = {
    "dj_per_octave": "Number of scales per octave (12 = dj of 1/12).",
    "s0": "Smallest scale, in time units. Empty = 2 time steps.",
    "max_period": "Largest period, in time units. Empty = rule of Grinsted et al. (2004).",
    "mother": "Mother wavelet: Morlet (k0 = 6), Paul (m = 4) or DOG (m = 2). Morlet is the usual choice. "
              "Phase (arrows and phase table) needs a complex wavelet: Morlet or Paul; DOG is real "
              "and gives no phase. The significance contour of the cross-wavelet transform is "
              "available for Morlet only. The point-wise red-noise test (contours) is calibrated for "
              "Morlet; with Paul and DOG it is somewhat liberal at short periods.",
    "gws_test": "Significance of the global spectrum: Monte Carlo (AR(1) surrogates) or the analytic chi-square test.",
    "nsim": "Number of AR(1) surrogates for the global-spectrum test. The test is valid for any number of at least 20, but more surrogates give more power; 1000 or more is recommended.",
    "mccount": "Number of AR(1) surrogate pairs for the coherence significance.",
    "null_length": "Length of the coherence surrogates. data (recommended): as long as the record, "
                   "with the same gaps; calibrated at all periods. grinsted: 6 times the largest scale, "
                   "as in the MATLAB code of Grinsted et al. (2004); use it only to reproduce that code "
                   "(somewhat liberal at the longest periods).",
    "seed": "Random seed; the same seed gives the same results.",
    "peak_frac": "A peak must reach this percentage of the largest value of the global spectrum.",
    "peak_pmin": "Peaks with shorter periods are not listed. Empty = all periods.",
    "period_unit": "Unit of the time column, written after the peak periods in the figure and in the "
                   "table headers (yr, days, ...). Empty = automatic: yr when the time column holds "
                   "dates, no unit when it holds plain numbers. Default period bands of the coherence "
                   "table are "
                   "in this unit: 0.5-1.25, 1.25-2, 2-4, 4-8, 8-16, 16-32, 32-64.",
    "min_duration": "Shortest significant interval listed, in time units. Empty = 1, or 2 % of the "
                    "record when it is shorter than 50 time units.",
    "merge_gap": "Significant intervals closer than this (time units) are merged. Empty = as for "
                 "the shortest interval.",
    "missing": "Value that marks missing data in the file (e.g. -999). Empty cells are always missing.",
}


class Tip:
    def __init__(self, widget, text):
        self.w, self.text, self.top = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _=None):
        x, y = self.w.winfo_rootx() + 20, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.top = tk.Toplevel(self.w)
        self.top.wm_overrideredirect(True)
        self.top.wm_geometry(f"+{x}+{y}")
        tk.Label(self.top, text=self.text, background="#FFFFE0", relief="solid", borderwidth=1,
                 wraplength=320, justify="left", padx=6, pady=3).pack()

    def hide(self, _=None):
        if self.top:
            self.top.destroy()
            self.top = None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Wavelet Coherence Toolkit  {__version__}")
        # fit the window to the screen (Windows display scaling included)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1100, int(sw * 0.92)), min(800, int(sh * 0.86))
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        self.minsize(min(760, w), min(520, h))
        self.v = {}
        s = dict(DEFAULTS)
        s.update(self._load_settings())
        for k, val in s.items():
            self.v[k] = tk.BooleanVar(value=val) if isinstance(DEFAULTS[k], bool) else tk.StringVar(value=val)
        self.df = None
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = None
        self.t0 = time.time()
        self.result = None
        self.canvas = None
        self.holder = None
        self._build()
        if self.v["file"].get() and os.path.exists(self.v["file"].get()):
            self._load_file(self.v["file"].get(), keep=True)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)

    # ---------------- layout
    def _build(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
        base = tkfont.nametofont("TkDefaultFont")
        base.configure(size=10)
        bold = (base.actual("family"), 10, "bold")
        style.configure("Run.TButton", font=bold, padding=(14, 4))
        style.configure("TNotebook.Tab", padding=(12, 4))
        style.configure("Treeview", rowheight=24)
        style.configure("Treeview.Heading", font=bold)
        style.configure("Status.TLabel", foreground="#333")
        style.configure("Card.TLabelframe.Label", font=bold)
        st = ttk.Frame(self, relief="sunken", padding=(8, 2))
        st.pack(fill="x", side="bottom")
        self.status = ttk.Label(st, text="Ready", style="Status.TLabel")
        self.status.pack(side="left")
        self.clock = ttk.Label(st, text="", style="Status.TLabel")
        self.clock.pack(side="right")
        pw = ttk.PanedWindow(self, orient="vertical")
        pw.pack(fill="both", expand=True, padx=8, pady=(8, 2))
        nb = ttk.Notebook(pw)
        pw.add(nb, weight=6)
        self.nb = nb
        nb.add(self._tab_data(nb), text="  1  Data  ")
        nb.add(self._tab_settings(nb), text="  2  Settings  ")
        nb.add(self._tab_output(nb), text="  3  Output  ")
        nb.add(self._tab_results(nb), text="  4  Results  ")
        low = ttk.Frame(pw)
        pw.add(low, weight=1)
        bar = ttk.Frame(low)
        bar.pack(fill="x", pady=(4, 0))
        self.run_btn = ttk.Button(bar, text="Run", style="Run.TButton", command=self._run)
        self.run_btn.pack(side="left")
        self.cancel_btn = ttk.Button(bar, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        ttk.Button(bar, text="Open output folder", command=self._open_out).pack(side="left", padx=4)
        self.docx_btn = ttk.Button(bar, text="Open Word tables", command=self._open_docx, state="disabled")
        self.docx_btn.pack(side="left", padx=4)
        ttk.Button(bar, text="About", command=self._about).pack(side="right")
        pr = ttk.Frame(low)
        pr.pack(fill="x", pady=4)
        self.pb = ttk.Progressbar(pr, mode="determinate", maximum=1.0)
        self.pb.pack(side="left", fill="x", expand=True)
        self.pct = ttk.Label(pr, text="", width=6, anchor="e")
        self.pct.pack(side="left", padx=(6, 0))
        lf = ttk.Frame(low)
        lf.pack(fill="both", expand=True, pady=(0, 2))
        self.log = tk.Text(lf, height=5, wrap="word", font=("Consolas", 9), state="disabled",
                           background="#FBFBFB", relief="flat")
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _row(self, parent, r, label, key, width=14, tip=True):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=4)
        e = ttk.Entry(parent, textvariable=self.v[key], width=width)
        e.grid(row=r, column=1, sticky="w", padx=6, pady=4)
        if tip and key in TIPS:
            Tip(e, TIPS[key])
        return e

    def _tab_data(self, nb):
        f = ttk.Frame(nb, padding=10)
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top, text="Data file (.csv, .txt, .xlsx, .xls):").pack(side="left")
        ttk.Entry(top, textvariable=self.v["file"], width=70).pack(side="left", padx=6, fill="x", expand=True)
        ttk.Button(top, text="Browse...", command=self._browse).pack(side="left")
        g = ttk.LabelFrame(f, text="Columns", padding=8)
        g.pack(fill="x", pady=10)
        self.cb = {}
        for r, (lab, key) in enumerate([("Time column", "time_col"), ("Series 1", "col_x"),
                                        ("Series 2 (for coherence)", "col_y")]):
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", padx=6, pady=4)
            c = ttk.Combobox(g, textvariable=self.v[key], width=30, state="readonly")
            c.grid(row=r, column=1, sticky="w", padx=6, pady=4)
            self.cb[key] = c
        self._row(g, 3, "Missing-value code", "missing")
        m = ttk.LabelFrame(f, text="Analysis", padding=8)
        m.pack(fill="x")
        for txt, val in [("Wavelet power spectrum of each series", "single"),
                         ("Coherence and cross-wavelet of the two series", "pair"),
                         ("Both", "both")]:
            ttk.Radiobutton(m, text=txt, value=val, variable=self.v["mode"]).pack(anchor="w")
        b = ttk.Frame(f)
        b.pack(fill="x", pady=8)
        ttk.Button(b, text="Check file", command=self._check).pack(side="left")
        ttk.Label(b, text="The plot shows the chosen series; the shaded part is the common period "
                         "used for coherence.", foreground="#555").pack(side="left", padx=10)
        sp = ttk.PanedWindow(f, orient="horizontal")
        sp.pack(fill="both", expand=True)
        self.check_txt = tk.Text(sp, height=10, width=44, wrap="word", font=("Consolas", 9),
                                 state="disabled", background="#F7F7F7", relief="flat")
        sp.add(self.check_txt, weight=2)
        pv = tk.Frame(sp, background="white")
        sp.add(pv, weight=3)
        self.prev_fig = Figure(figsize=(5, 3), dpi=90)
        self.prev_canvas = FigureCanvasTkAgg(self.prev_fig, master=pv)
        self.prev_canvas.get_tk_widget().pack(fill="both", expand=True)
        for key in ("time_col", "col_x", "col_y"):
            self.cb[key].bind("<<ComboboxSelected>>", lambda e: self._preview())
        return f

    def _tab_settings(self, nb):
        f = ttk.Frame(nb, padding=10)
        a = ttk.LabelFrame(f, text="Scales", padding=8)
        a.grid(row=0, column=0, sticky="nw", padx=4, pady=4)
        self._row(a, 0, "Scales per octave", "dj_per_octave")
        self._row(a, 1, "Smallest scale s0", "s0")
        self._row(a, 2, "Largest period", "max_period")
        ttk.Label(a, text="Mother wavelet").grid(row=3, column=0, sticky="w", padx=6, pady=4)
        cm = ttk.Combobox(a, textvariable=self.v["mother"], values=["MORLET", "PAUL", "DOG"],
                          width=12, state="readonly")
        cm.grid(row=3, column=1, sticky="w", padx=6)
        Tip(cm, TIPS["mother"])
        b = ttk.LabelFrame(f, text="Significance", padding=8)
        b.grid(row=0, column=1, sticky="nw", padx=4, pady=4)
        ttk.Label(b, text="Global spectrum test").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        c = ttk.Combobox(b, textvariable=self.v["gws_test"], values=["montecarlo", "analytic"],
                         width=12, state="readonly")
        c.grid(row=0, column=1, sticky="w", padx=6)
        Tip(c, TIPS["gws_test"])
        self._row(b, 1, "Surrogates (global spectrum)", "nsim")
        self._row(b, 2, "Surrogate pairs (coherence)", "mccount")
        ttk.Label(b, text="Surrogate length (coherence)").grid(row=4, column=0, sticky="w", padx=6, pady=4)
        cn = ttk.Combobox(b, textvariable=self.v["null_length"], values=["data", "grinsted"],
                          width=12, state="readonly")
        cn.grid(row=4, column=1, sticky="w", padx=6)
        Tip(cn, TIPS["null_length"])
        self._row(b, 3, "Random seed", "seed")
        p = ttk.LabelFrame(f, text="Peaks of the global spectrum", padding=8)
        p.grid(row=1, column=0, sticky="nw", padx=4, pady=4)
        self._row(p, 0, "Minimum height (% of maximum)", "peak_frac")
        self._row(p, 1, "Shortest period listed", "peak_pmin")
        self._row(p, 2, "Shortest interval listed", "min_duration")
        self._row(p, 3, "Merge intervals closer than", "merge_gap")
        L = ttk.LabelFrame(f, text="Figure labels", padding=8)
        L.grid(row=1, column=1, sticky="nw", padx=4, pady=4)
        self._row(L, 0, "Time axis label", "time_label", width=24, tip=False)
        self._row(L, 1, "Period axis label", "period_label", width=24, tip=False)
        self._row(L, 2, "Power units (e.g. nT$^2$)", "units", width=24, tip=False)
        self._row(L, 3, "Time unit (peaks, tables)", "period_unit", width=24)
        C = ttk.LabelFrame(f, text="Figure colours", padding=8)
        C.grid(row=2, column=0, columnspan=2, sticky="nw", padx=4, pady=4)
        ttk.Label(C, text="Colour map (spectra)").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        cmb = ttk.Combobox(C, textvariable=self.v["cmap"], values=COLORMAPS, width=14, state="readonly")
        cmb.grid(row=0, column=1, sticky="w", padx=6)
        Tip(cmb, "Colours of the wavelet power, cross-wavelet and coherence maps. viridis, cividis, "
                 "plasma, magma and inferno are readable by colour-blind readers and in grey-scale "
                 "print; gray is for black-and-white figures; RdBu_r and twilight are diverging "
                 "and cyclic maps; turbo and jet are rainbow maps.")
        ttk.Checkbutton(C, text="Reverse", variable=self.v["cmap_reverse"]).grid(row=0, column=2,
                                                                                 sticky="w", padx=6)
        self.swatch = {}
        for r, (key, lab) in enumerate((("color_x", "Series 1 line (global spectrum)"),
                                        ("color_y", "Series 2 line (global spectrum)")), start=1):
            ttk.Label(C, text=lab).grid(row=r, column=0, sticky="w", padx=6, pady=4)
            sw = tk.Label(C, width=4, relief="solid", borderwidth=1)
            sw.grid(row=r, column=1, sticky="w", padx=6)
            self.swatch[key] = sw
            ttk.Button(C, text="Choose...", command=lambda k=key: self._pick_color(k)).grid(
                row=r, column=2, sticky="w", padx=6)
        self._paint_swatches()
        ttk.Button(f, text="Restore defaults", command=self._defaults).grid(row=4, column=0, sticky="w",
                                                                            padx=4, pady=10)
        note = ("Fixed settings: zero padding, AR(1) red noise with lag-1 "
                "estimated from each series, 95 % level. Missing values are filled by linear "
                "interpolation and reported.")
        ttk.Label(f, text=note, wraplength=760, foreground="#555").grid(row=5, column=0, columnspan=2,
                                                                       sticky="w", padx=6)
        return f

    def _tab_output(self, nb):
        f = ttk.Frame(nb, padding=10)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=4)
        ttk.Label(r, text="Output folder:").pack(side="left")
        ttk.Entry(r, textvariable=self.v["out_dir"], width=70).pack(side="left", padx=6, fill="x", expand=True)
        ttk.Button(r, text="Browse...", command=self._browse_out).pack(side="left")
        r2 = ttk.Frame(f)
        r2.pack(fill="x", pady=4)
        ttk.Label(r2, text="File name prefix:").pack(side="left")
        ttk.Entry(r2, textvariable=self.v["name"], width=24).pack(side="left", padx=6)
        r3 = ttk.Frame(f)
        r3.pack(fill="x", pady=4)
        ttk.Checkbutton(r3, text="Save figures as PNG (300 dpi)", variable=self.v["save_png"]).pack(side="left")
        ttk.Checkbutton(r3, text="Save figures as PDF", variable=self.v["save_pdf"]).pack(side="left", padx=12)
        ttk.Checkbutton(r3, text="Save tables in Word (.docx)", variable=self.v["save_docx"]).pack(side="left")
        info = ("Each run is saved in its own folder, named with the date and time, inside the output "
                "folder, so earlier runs are kept. Tables are also written as CSV (peaks, global "
                "spectrum, significant intervals, phase by band) with a JSON summary and the settings "
                "used.")
        ttk.Label(f, text=info, wraplength=760, foreground="#555").pack(anchor="w", pady=8)
        return f

    def _tab_results(self, nb):
        f = ttk.Frame(nb, padding=6)
        card = ttk.LabelFrame(f, text="Summary of the run", style="Card.TLabelframe", padding=6)
        card.pack(fill="x")
        self.summary = tk.Text(card, height=5, wrap="word", font=("Consolas", 9), state="disabled",
                               background="#F4F8FB", relief="flat")
        self.summary.pack(fill="x")
        self.rnb = ttk.Notebook(f)
        self.rnb.pack(fill="both", expand=True, pady=(6, 0))
        # figures
        ff = ttk.Frame(self.rnb, padding=4)
        self.rnb.add(ff, text="Figures")
        top = ttk.Frame(ff)
        top.pack(fill="x")
        self.fig_btns = ttk.Frame(top)
        self.fig_btns.pack(side="left")
        self.fig_idx = tk.IntVar(value=0)
        ttk.Button(top, text="Save figure as...", command=self._save_fig).pack(side="right")
        ttk.Button(top, text="Open in new window", command=self._pop_fig).pack(side="right", padx=4)
        self.fig_frame = ttk.Frame(ff)
        self.fig_frame.pack(fill="both", expand=True, pady=(4, 0))
        self.fig_frame.bind("<Configure>", lambda e: self._fit_fig())
        # tables
        self.tables = {}
        for key, note in (("Peaks", "Green = significant at 95 %; bold green with * = also "
                                    "family-wise significant. Valid samples = number of observed "
                                    "(not gap-filled) samples averaged into the global spectrum "
                                    "at the peak period (outside the cone of influence); few of "
                                    "them = weak evidence."),
                          ("Coherence", "Phase: 0 = in phase, 180 = anti-phase; positive = "
                                        "series 1 leads. Only significant areas outside the "
                                        "cone of influence are used."),
                          ("Intervals", "Times with point-wise significant power or coherence "
                                        "in each band (95 %, not corrected for testing many points: "
                                        "pure noise also gives some intervals).")):
            tf = ttk.Frame(self.rnb, padding=4)
            self.rnb.add(tf, text=key)
            hb = ttk.Frame(tf)
            hb.pack(fill="x")
            ttk.Label(hb, text=note, foreground="#555").pack(side="left")
            ttk.Button(hb, text="Export CSV...", command=lambda k=key: self._export_table(k)).pack(side="right")
            ttk.Button(hb, text="Copy", command=lambda k=key: self._copy_table(k)).pack(side="right", padx=4)
            body = ttk.Frame(tf)
            body.pack(fill="both", expand=True, pady=(4, 0))
            tv = ttk.Treeview(body, show="headings")
            ys = ttk.Scrollbar(body, orient="vertical", command=tv.yview)
            xs = ttk.Scrollbar(body, orient="horizontal", command=tv.xview)
            tv.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
            tv.grid(row=0, column=0, sticky="nsew")
            ys.grid(row=0, column=1, sticky="ns")
            xs.grid(row=1, column=0, sticky="ew")
            body.rowconfigure(0, weight=1)
            body.columnconfigure(0, weight=1)
            tv.tag_configure("sig", foreground="#1B6E20")
            tv.tag_configure("fw", foreground="#1B6E20", background="#E8F5E9",
                             font=(tkfont.nametofont("TkDefaultFont").actual("family"), 10, "bold"))
            tv.tag_configure("odd", background="#FAFAFA")
            self.tables[key] = tv
        self._table_data = {}
        return f

    # ---------------- actions
    def _browse(self):
        p = filedialog.askopenfilename(filetypes=[("Data files", "*.csv *.txt *.xlsx *.xls"),
                                                  ("All files", "*.*")])
        if p:
            self.v["file"].set(p)
            self._load_file(p)

    @staticmethod
    def _stamp(path):
        """Modification time and size: a file saved again under the same name
        is read again."""
        try:
            st = os.stat(path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _load_file(self, path, keep=False):
        self.loaded_stamp = self._stamp(path)
        try:
            df = read_table(path)
            if len(df) == 0 or len(df.columns) == 0:
                raise ValueError("the file has no data rows")
        except Exception as e:
            # never keep the previous file's table after a failed load
            self.df, self.loaded_path = None, None
            self._preview()
            messagebox.showerror("File", f"Could not read the file:\n{e}")
            return False
        self.df = df
        cols = list(self.df.columns)
        self.loaded_path = path
        self.cb["time_col"]["values"] = cols
        self.cb["col_x"]["values"] = cols
        self.cb["col_y"]["values"] = [""] + cols
        if not keep or self.v["time_col"].get() not in cols:
            self.v["time_col"].set(cols[0])
            self.v["col_x"].set(cols[1] if len(cols) > 1 else "")
            self.v["col_y"].set(cols[2] if len(cols) > 2 else "")
        if not self.v["out_dir"].get():
            self.v["out_dir"].set(os.path.join(os.path.dirname(path), "wavelet_output"))
        self._log(f"Loaded {os.path.basename(path)}: {len(self.df)} rows, columns {cols}")
        self.status.configure(text=f"Loaded {os.path.basename(path)}")
        self._preview()
        return True

    def _preview(self):
        """Plot the chosen series; shade the period common to both."""
        fig = self.prev_fig
        fig.clear()
        if self.df is None:
            self.prev_canvas.draw_idle()
            return
        cols = [c for c in (self.v["col_x"].get(), self.v["col_y"].get()) if c]
        try:
            t, _ = time_axis(self.df[self.v["time_col"].get()])
            axs = fig.subplots(max(1, len(cols)), 1, sharex=True, squeeze=False)[:, 0]
            spans = []
            for ax, c, colr in zip(axs, cols, ("#B2182B", "#2166AC")):
                v = column_values(self.df, c, self.v["missing"].get())
                ok = np.isfinite(v)
                if not ok.any():
                    ax.text(0.5, 0.5, f"'{c}' has no numbers", ha="center", transform=ax.transAxes)
                    continue
                spans.append((t[ok][0], t[ok][-1]))
                ax.plot(t, v, lw=0.6, color=colr)
                ax.set_title(f"{c}: {t[ok][0]:.2f} to {t[ok][-1]:.2f}, {int((~ok).sum())} missing",
                             fontsize=8, loc="left")
                ax.tick_params(labelsize=7)
            if len(spans) == 2:
                a, b = max(s[0] for s in spans), min(s[1] for s in spans)
                for ax in axs:
                    if b > a:
                        ax.axvspan(a, b, color="0.85", zorder=0)
            fig.tight_layout(pad=0.6)
        except Exception as e:
            fig.text(0.5, 0.5, f"Cannot plot: {e}", ha="center", va="center", fontsize=8, wrap=True)
        self.prev_canvas.draw_idle()

    def _current_df(self):
        """The table of the file named in the path box (read again if the path changed)."""
        path = self.v["file"].get().strip()
        if not path:
            self.df, self.loaded_path = None, None
            self._preview()
            raise FileNotFoundError("choose a data file (tab 1)")
        if not os.path.exists(path):
            self.df, self.loaded_path = None, None      # never show the previous file
            self._preview()
            raise FileNotFoundError(f"file not found: {path}")
        if (path != getattr(self, "loaded_path", None) or self.df is None
                or self._stamp(path) != getattr(self, "loaded_stamp", None)):
            if not self._load_file(path, keep=True):
                raise FileNotFoundError(f"could not read the file: {path}")
        return self.df

    def _check(self):
        try:
            self._current_df()
        except FileNotFoundError as e:
            self.check_txt.configure(state="normal")
            self.check_txt.delete("1.0", "end")
            self.check_txt.insert("end", f"ERROR: {e}")
            self.check_txt.configure(state="disabled")
            return
        if self.df is None:
            messagebox.showinfo("Check file", "Choose a data file first.")
            return
        cols = [c for c in (self.v["col_x"].get(), self.v["col_y"].get()) if c]
        try:
            txt = check_file(self.df, self.v["time_col"].get(), cols, self.v["missing"].get())
        except Exception as e:
            txt = f"ERROR: {e}"
        self.check_txt.configure(state="normal")
        self.check_txt.delete("1.0", "end")
        self.check_txt.insert("end", txt)
        self.check_txt.configure(state="disabled")
        self._preview()

    def _browse_out(self):
        p = filedialog.askdirectory()
        if p:
            self.v["out_dir"].set(p)

    def _defaults(self):
        for k in ("dj_per_octave", "s0", "max_period", "mother", "gws_test", "nsim", "mccount", "null_length", "seed",
                  "peak_frac", "peak_pmin", "min_duration", "merge_gap", "cmap", "cmap_reverse", "color_x", "color_y"):
            self.v[k].set(DEFAULTS[k])
        self._paint_swatches()

    def _paint_swatches(self):
        for k, sw in getattr(self, "swatch", {}).items():
            try:
                sw.configure(background=self.v[k].get())
            except tk.TclError:
                sw.configure(background=DEFAULTS[k])
                self.v[k].set(DEFAULTS[k])

    def _pick_color(self, key):
        rgb, hexcol = colorchooser.askcolor(color=self.v[key].get(), parent=self,
                                            title="Choose a colour")
        if hexcol:
            self.v[key].set(hexcol)
            self._paint_swatches()

    def _params(self):
        p = {k: var.get() for k, var in self.v.items()}
        if not p["file"] or not os.path.exists(p["file"]):
            raise ValueError("choose a data file (tab 1)")
        if not p["col_x"]:
            raise ValueError("choose Series 1 (tab 1)")
        if p["mode"] in ("pair", "both") and not p["col_y"]:
            if p["mode"] == "pair":
                raise ValueError("choose Series 2 for coherence (tab 1)")
            p["mode"] = "single"
        if p["mode"] in ("pair", "both") and p.get("mother", "").upper() == "DOG":
            raise ValueError("coherence needs a complex wavelet: choose Morlet or Paul in tab 2, "
                             "or run the power spectrum only")
        if p["col_y"] == p["col_x"]:
            raise ValueError("Series 1 and Series 2 are the same column")
        for k, lab in (("dj_per_octave", "Scales per octave"), ("peak_frac", "Minimum height")):
            try:
                if float(p[k]) <= 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{lab} must be a positive number (tab 2)")
        need = [("mccount", "Surrogate pairs (coherence)")] if p["mode"] in ("pair", "both") else []
        if p["gws_test"] == "montecarlo" and p["mode"] in ("single", "both"):
            need.append(("nsim", "Surrogates (global spectrum)"))
        for k, lab in need:
            try:
                ok = _whole(p[k], lab) >= 20
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{lab} must be a whole number of at least 20 "
                                 "(1000 or more is recommended) (tab 2)")
        for k, lab in (("s0", "Smallest scale"), ("max_period", "Largest period"),
                       ("min_duration", "Shortest interval"), ("merge_gap", "Merge gap")):
            if p[k] not in ("", None):
                try:
                    if not float(p[k]) > 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"{lab} must be a positive number or empty (tab 2)")
        if p["seed"] not in ("", None):
            try:
                _whole(p["seed"], "Random seed")
            except ValueError:
                raise ValueError("Random seed must be a whole number or empty (tab 2)")
        from matplotlib.colors import is_color_like
        for k, lab in (("color_x", "Series 1 line colour"), ("color_y", "Series 2 line colour")):
            if not is_color_like(p[k]):
                raise ValueError(f"{lab} is not a valid colour (tab 2)")
        figure_cmap(p)
        if not p["out_dir"]:
            raise ValueError("choose an output folder (tab 3)")
        return p

    def _run(self):
        try:
            self._current_df()
            p = self._params()
        except (ValueError, FileNotFoundError) as e:
            messagebox.showwarning("Settings", str(e))
            return
        self._save_settings()
        self.stop_flag.clear()
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.pb["value"] = 0
        self.pct.configure(text="0 %")
        self.docx_btn.configure(state="disabled")
        self._log("-" * 60)
        self.t0 = time.time()
        self.status.configure(text="Running...")
        self._tick()

        def work():
            try:
                res = run_job(p, log=lambda m: self.q.put(("log", m)),
                              progress=lambda f: self.q.put(("progress", f)),
                              should_stop=self.stop_flag.is_set)
                self.q.put(("done", res))
            except Cancelled:
                self.q.put(("cancelled", None))
            except Exception as e:
                self.q.put(("error", f"{e}\n\n{traceback.format_exc(limit=3)}"))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _tick(self):
        if self.worker is not None and self.worker.is_alive():
            s = int(time.time() - self.t0)
            self.clock.configure(text=f"Elapsed {s // 60:d}:{s % 60:02d}")
            self.after(500, self._tick)

    def _cancel(self):
        self.stop_flag.set()
        self._log("Cancelling after the current step...")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self._log(val)
                    if not val.startswith(" "):
                        self.status.configure(text=val)
                elif kind == "progress":
                    self.pb["value"] = val
                    self.pct.configure(text=f"{100 * val:.0f} %")
                elif kind == "done":
                    self._finish()
                    self.status.configure(text=f"Finished in {val.get('elapsed', 0):.1f} s")
                    self._show_results(val)
                    for w in val.get("warnings", []):
                        messagebox.showwarning("Word tables", w)
                elif kind == "cancelled":
                    self._finish()
                    self._log("Cancelled.")
                    self.status.configure(text="Cancelled")
                elif kind == "error":
                    self._finish()
                    self.status.configure(text="Stopped with an error (see the log)")
                    self._log("ERROR: " + val.splitlines()[0])
                    messagebox.showerror("Error", val)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self):
        self.run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")

    def _show_results(self, res):
        self.result = res
        for w in self.fig_btns.winfo_children():
            w.destroy()
        for i, (title, _) in enumerate(res["figures"]):
            ttk.Radiobutton(self.fig_btns, text=title, value=i, variable=self.fig_idx,
                            style="Toolbutton", command=self._show_fig).pack(side="left", padx=2)
        self.fig_idx.set(0)
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", run_summary(res))
        self.summary.configure(state="disabled")
        self._fill_table(res)
        self.docx_btn.configure(state="normal" if res.get("docx") else "disabled")
        self.nb.select(3)
        self.rnb.select(0)
        self.update_idletasks()
        if res["figures"]:
            self._show_fig()

    def _show_fig(self):
        if not self.result or not self.result["figures"]:
            return
        i = self.fig_idx.get()
        for w in self.fig_frame.winfo_children():
            w.destroy()
        fig = self.result["figures"][i][1]
        if not hasattr(fig, "_paper_inches"):
            fig._paper_inches = tuple(fig.get_size_inches())
        self.holder = tk.Frame(self.fig_frame, background="white")
        self.canvas = FigureCanvasTkAgg(fig, master=self.holder)
        tb = NavigationToolbar2Tk(self.canvas, self.fig_frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.holder.pack(fill="both", expand=True)
        self.canvas.get_tk_widget().place(relx=0.5, rely=0.5, anchor="center")
        self.update_idletasks()
        self._fit_fig()

    def _new_figure(self):
        i = self.fig_idx.get()
        makers = self.result.get("figure_makers") or []
        if i < len(makers):
            return self.result["figures"][i][0], makers[i]()
        return self.result["figures"][i]

    def _pop_fig(self):
        if not self.result or not self.result["figures"]:
            return
        title, fig = self._new_figure()
        top = tk.Toplevel(self)
        top.title(title)
        w_in, h_in = fig.get_size_inches()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        dpi = min(0.9 * sw / w_in, 0.85 * sh / h_in, 110)
        fig.set_dpi(dpi)
        cv = FigureCanvasTkAgg(fig, master=top)
        tb = NavigationToolbar2Tk(cv, top, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        cv.get_tk_widget().pack(fill="both", expand=True)
        cv.draw()

    def _save_fig(self):
        if not self.result or not self.result["figures"]:
            return
        title = self.result["figures"][self.fig_idx.get()][0]
        stem = "power" if title.startswith("Wavelet") else "coherence"
        path = filedialog.asksaveasfilename(
            initialdir=self.result.get("run_dir"), initialfile=f"{self.v['name'].get()}_{stem}",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("TIFF image", "*.tif *.tiff"),
                       ("SVG", "*.svg"), ("EPS", "*.eps")])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        dpi = 300
        if ext in (".png", ".tif", ".tiff"):
            dpi = simpledialog.askinteger("Resolution", "Resolution (dots per inch):", parent=self,
                                          initialvalue=300, minvalue=72, maxvalue=1200)
            if not dpi:
                return
        _, fig = self._new_figure()
        kw = dict(pil_kwargs={"compression": "tiff_lzw"}) if ext in (".tif", ".tiff") else {}
        try:
            with matplotlib.rc_context(PAPER_STYLE):
                fig.savefig(path, dpi=dpi, bbox_inches="tight", **kw)
            self._log(f"Figure saved: {path}")
        except Exception as e:
            messagebox.showerror("Save figure", str(e))

    def _fit_fig(self):
        """Show the figure with its saved proportions (no stretching): the
        whole figure is scaled to fit the free space."""
        if not self.canvas or not self.holder or not self.holder.winfo_exists():
            return
        fig = self.canvas.figure
        w_in, h_in = fig._paper_inches
        W, H = self.holder.winfo_width(), self.holder.winfo_height()
        if W < 50 or H < 50:
            return
        dpi = max(20.0, min(W / w_in, H / h_in) * 0.98)
        if abs(dpi - fig.dpi) < 0.5 and fig.get_size_inches()[0] == w_in:
            return
        fig.set_dpi(dpi)
        fig.set_size_inches(w_in, h_in, forward=False)
        self.canvas.get_tk_widget().configure(width=int(w_in * dpi), height=int(h_in * dpi))
        self.canvas.draw_idle()

    def _fill_table(self, res):
        self._table_data = result_tables(res)
        for i, key in enumerate(("Peaks", "Coherence", "Intervals")):
            tv = self.tables[key]
            tv.delete(*tv.get_children())
            cols, rows, tags, _ = self._table_data.get(key, ((), [], [], []))
            tv["columns"] = cols
            for c in cols:
                tv.heading(c, text=c)
                tv.column(c, width=max(90, 9 * len(c) + 20), anchor="center", stretch=True)
            for j, (row, tg) in enumerate(zip(rows, tags)):
                tv.insert("", "end", values=row, tags=(tg,) if tg else (("odd",) if j % 2 else ()))
            self.rnb.tab(i + 1, text=f"{key} ({len(rows)})" if cols else key,
                         state="normal" if cols else "disabled")

    def _copy_table(self, key):
        if key not in self._table_data:
            return
        cols, rows, _, _ = self._table_data[key]
        self.clipboard_clear()
        self.clipboard_append(table_to_text(cols, rows))
        self.status.configure(text=f"{key} table copied ({len(rows)} rows); paste into Excel or Word")

    def _export_table(self, key):
        if key not in self._table_data:
            return
        cols, _, _, raw = self._table_data[key]
        path = filedialog.asksaveasfilename(initialdir=(self.result or {}).get("run_dir"),
                                            initialfile=f"{self.v['name'].get()}_{key.lower()}.csv",
                                            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            pd.DataFrame(raw, columns=cols).to_csv(path, index=False)   # full precision
            self._log(f"Table saved: {path}")

    def _open_docx(self):
        f = (self.result or {}).get("docx")
        if f and os.path.exists(f):
            self._open_path(f)

    def _open_path(self, d):
        if sys.platform.startswith("win"):
            os.startfile(d)
        elif sys.platform == "darwin":
            os.system(f'open "{d}"')
        else:
            os.system(f'xdg-open "{d}"')

    def _open_out(self):
        d = self.result["run_dir"] if self.result and self.result.get("run_dir") else self.v["out_dir"].get()
        if d and os.path.isdir(d):
            self._open_path(d)
        else:
            messagebox.showinfo("Output", "The output folder does not exist yet.")

    def _about(self):
        messagebox.showinfo("About", f"Wavelet Coherence Toolkit {__version__}\n\n"
                                     "Methods: Torrence and Compo (1998); Grinsted et al. (2004).\n"
                                     "Licence: MIT.")

    def _log(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _load_settings(self):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                s = json.load(f)
            return {k: v for k, v in s.items() if k in DEFAULTS}
        except Exception:
            return {}

    def _save_settings(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump({k: var.get() for k, var in self.v.items()}, f, indent=1)
        except Exception:
            pass

    def _close(self):
        self._save_settings()
        self.stop_flag.set()
        self.destroy()


def main():
    matplotlib.rcParams.update(PAPER_STYLE)
    App().mainloop()


if __name__ == "__main__":
    main()
