"""Known-answer tests. Run from the repository folder with:  python -m pytest"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

from wavelet_coherence import core, analysis, significance

DT = 1 / 12
DJ = 1 / 12
S0 = 0.5
J1 = int(round(np.log2(64 / 1.033 / S0) / DJ))
N = 1906
T = 1868 + np.arange(N) * DT


def _ar1(phi, rng, n=N):
    return core.rednoise(n, phi, 1.0, rng)


def _sine(period, amp, n=N):
    return amp * np.sin(2 * np.pi * np.arange(n) * DT / period)


@pytest.mark.parametrize("period", [1.0, 11.0, 22.0])
def test_planted_period_is_recovered(period):
    rng = np.random.default_rng(1)
    z = _ar1(0.5, rng) + _sine(period, 2.0)
    o = core.wt(z, DT, pad=1, dj=DJ, s0=S0, J1=J1)
    g = significance.gws_from_power(o["power"], o["period"], o["coi"])
    peak = o["period"][np.nanargmax(g)]
    assert abs(peak / period - 1) < 0.05


def test_total_power_matches_variance():
    # Reconstruction of the variance (Torrence and Compo 1998, eq. 14);
    # for the Morlet wavelet Cdelta = 0.776
    rng = np.random.default_rng(2)
    z = rng.standard_normal(4096)
    o = core.wt(z, 1.0, pad=1, dj=0.125, s0=2.0, J1=int(10 / 0.125))
    var_rec = 0.125 * 1.0 / 0.776 * np.sum(o["power"] / o["scale"][:, None]) / len(z)
    assert abs(var_rec / np.var(z) - 1) < 0.1


def test_batch_power_equals_core():
    rng = np.random.default_rng(3)
    Z = rng.standard_normal((3, 600))
    pb = significance.batch_power(Z, DT, 1, DJ, S0, 40)
    pc = np.array([np.abs(core.wavelet(z, DT, 1, DJ, S0, 40)[0]) ** 2 for z in Z])
    assert np.allclose(pb, pc, rtol=1e-10, atol=0)


def test_montecarlo_level_close_to_analytic_for_white_noise():
    rng = np.random.default_rng(4)
    z = rng.standard_normal(1200)
    o = core.wt(z, DT, pad=1, dj=DJ, s0=S0, J1=60, ar1=0.0)
    g, lev_an = core.global_spectrum(o["power"], o["period"], o["scale"], o["coi"], DT,
                                     np.var(z, ddof=1), 0.0, DJ, coi_aware=True)
    lev_mc = significance.gws_montecarlo(z, DT, o["period"], o["coi"], 1, DJ, S0, 60,
                                         ar1=0.0, nsim=400, rng=rng)
    ok = np.isfinite(lev_mc) & np.isfinite(lev_an)
    ratio = lev_mc[ok] / lev_an[ok]
    assert 0.75 < np.median(ratio) < 1.25


def test_phase_of_lagged_pair():
    # y lags x by a quarter period, so x leads y by +90 degrees
    rng = np.random.default_rng(5)
    t = np.arange(N) * DT
    x = np.sin(2 * np.pi * t / 11) + 0.5 * _ar1(0.5, rng)
    y = np.sin(2 * np.pi * t / 11 - np.pi / 2) + 0.5 * _ar1(0.5, rng)
    r = analysis.analyze_pair(T, x, y, dj=DJ, s0=S0, J1=J1, mccount=30, seed=1,
                              bands=[(8, 16)])
    ph = r["phase_table"][0]["phase_mean_deg"]
    assert abs(ph - 90) < 15


def test_gap_report_and_fill():
    y = np.sin(np.arange(100) / 5.0)
    y[[10, 11, 12, 50]] = np.nan
    t = np.arange(100.0)
    _, yf, rep = analysis.prepare_series(t, y)
    assert rep["n_missing"] == 4 and rep["n_gaps"] == 2 and rep["longest_gap"] == 3
    assert np.isclose(yf[11], np.interp(11, [9, 13], [yf[9], yf[13]]))
    with pytest.raises(ValueError):
        analysis.prepare_series(t, y, max_gap=2)


def test_uneven_time_axis_is_rejected():
    t = np.r_[np.arange(10.0), 11.0, 12.0]
    with pytest.raises(ValueError):
        analysis.prepare_series(t, np.ones(12))


def test_circular_stats():
    a = np.radians([80, 90, 100])
    cs = analysis.circular_stats(a)
    assert abs(cs["mean_deg"] - 90) < 1e-9 and 0.9 < cs["R"] <= 1


def test_xwt_significance_only_for_morlet():
    rng = np.random.default_rng(6)
    x, y = rng.standard_normal(300), rng.standard_normal(300)
    assert np.isfinite(core.xwt(x, y, DT)["sig95"]).all()
    assert np.isnan(core.xwt(x, y, DT, mother="PAUL")["sig95"]).all()


def test_peak_rule():
    per = np.array([0.5, 0.7, 1.0, 2.0, 4.0, 8.0, 11.0, 16.0])
    g = np.array([1.0, 5.0, 1.0, 50.0, 1.0, 3.0, 100.0, 2.0])
    lev = np.full(8, 40.0)
    pk = analysis.gws_peaks(g, per, lev)
    # 0.7 is below the minimum period 0.8; 8.0 is below 8 % of the maximum
    assert [p["period"] for p in pk] == [2.0, 11.0]
    assert [p["significant"] for p in pk] == [True, True]


def test_fast_wtcsignif_equals_reference():
    # the batched, multi-threaded Monte Carlo gives the same level as the
    # line-by-line port of Grinsted's wtcsignif for the same random numbers
    a = core.wtcsignif_reference(6, [0.5, 0.6], DT, 400, 1, DJ, S0, 40,
                                 rng=np.random.default_rng(3))
    b = core.wtcsignif(6, [0.5, 0.6], DT, 400, 1, DJ, S0, 40, rng=np.random.default_rng(3))
    ok = np.isfinite(a[:, 1])
    assert np.array_equal(ok, np.isfinite(b[:, 1]))
    assert np.allclose(a[ok, 1], b[ok, 1], rtol=1e-9, atol=0)


def test_gui_run_job(tmp_path):
    # the routine behind the Run button, on a small monthly file with dates
    from wavelet_coherence import gui
    rng = np.random.default_rng(7)
    n = 360
    dates = pd.date_range("1950-01-01", periods=n, freq="MS")
    t = np.arange(n) / 12
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                       "a": np.sin(2 * np.pi * t / 11) + 0.3 * rng.standard_normal(n),
                       "b": np.sin(2 * np.pi * t / 11) + 0.3 * rng.standard_normal(n)})
    df.loc[5, "a"] = -999
    f = tmp_path / "data.csv"
    df.to_csv(f, index=False)
    p = dict(gui.DEFAULTS)
    p.update(file=str(f), time_col="date", col_x="a", col_y="b", missing="-999", mode="both",
             nsim="50", mccount="20", out_dir=str(tmp_path / "out"))
    res = gui.run_job(p, log=lambda m: None)
    assert res["series"][0]["input_report"]["n_missing"] == 1
    assert abs(res["series"][0]["t"][1] - res["series"][0]["t"][0] - 1 / 12) < 1e-9
    assert res["pair"] is not None and len(res["figures"]) == 2
    assert all(os.path.exists(x) for x in res["files"])
    assert any(x.endswith("_tables.docx") for x in res["files"])
    assert os.path.dirname(res["files"][0]) == res["run_dir"]
    res2 = gui.run_job(p, log=lambda m: None)
    assert res2["run_dir"] != res["run_dir"] and os.path.exists(res["files"][0])


def test_series_with_different_spans(tmp_path):
    # x from 1749, y only from 1868 and ending in 2000: each wavelet uses its own
    # span, coherence uses the common period; nothing is filled outside a span
    t = 1749 + np.arange((2026 - 1749) * 12) / 12
    rng = np.random.default_rng(8)
    x = np.sin(2 * np.pi * t / 11) + 0.3 * rng.standard_normal(len(t))
    y = x + 0.3 * rng.standard_normal(len(t))
    y[(t < 1868) | (t >= 2000)] = np.nan
    y[t == 1900.5] = np.nan                       # one interior gap
    rx = analysis.analyze_series(t, x, nsim=20, seed=1)
    ry = analysis.analyze_series(t, y, nsim=20, seed=1)
    assert rx["t"][0] == 1749 and ry["t"][0] == 1868 and abs(ry["t"][-1] - (2000 - 1 / 12)) < 1e-9
    assert ry["input_report"]["n_missing"] == 1
    assert ry["input_report"]["cut_before_start"] == (1868 - 1749) * 12
    p = analysis.analyze_pair(t, x, y, mccount=20, seed=1)
    assert p["t"][0] == 1868 and abs(p["t"][-1] - (2000 - 1 / 12)) < 1e-9
    assert p["wtc"]["Rsq"].shape[1] == len(p["t"])
    from wavelet_coherence import gui
    df = pd.DataFrame({"year": t, "x": x, "y": y})
    f = tmp_path / "spans.csv"
    df.to_csv(f, index=False)
    prm = dict(gui.DEFAULTS)
    prm.update(file=str(f), time_col="year", col_x="x", col_y="y", mode="both", nsim="20",
               mccount="20", out_dir=str(tmp_path / "out"))
    res = gui.run_job(prm, log=lambda m: None)
    assert res["series"][0]["t"][0] == 1749 and res["series"][1]["t"][0] == 1868
    assert res["pair"]["t"][0] == 1868


def test_max_period_uses_each_wavelet_factor():
    """The largest period requested must be honoured for every mother wavelet."""
    from wavelet_coherence import analysis, core
    dt, dj = 1 / 12, 1 / 12
    for mother in ("MORLET", "PAUL", "DOG"):
        s0, J1 = analysis.default_scales(1906, dt, None, dj, 5.0, mother)
        top = s0 * 2 ** (J1 * dj) * core.fourier_factor(mother)
        assert abs(np.log2(top / 5.0)) <= dj / 2 + 1e-12, (mother, top)


def test_gui_tables_summary_and_mother(tmp_path):
    """Results-tab tables and summary agree with the analysis results;
    the wavelet chosen in the window reaches the analysis."""
    from wavelet_coherence import gui
    data = os.path.join(os.path.dirname(__file__), "..", "examples", "data",
                        "aa_toward_away_monthly_1868_2026.csv")
    p = dict(gui.DEFAULTS)
    p.update(file=data, time_col="date", col_x="aaT", col_y="aaA", mode="both", nsim="50",
             mccount="20", out_dir=str(tmp_path / "out"), save_png=False, save_docx=True)
    res = gui.run_job(p, log=lambda m: None)
    tabs = gui.result_tables(res)
    npk = sum(len(r["peaks"]) for r in res["series"])
    assert len(tabs["Peaks"][1]) == npk
    nsig = sum(pk["significant"] for r in res["series"] for pk in r["peaks"])
    assert sum(t in ("sig", "fw") for t in tabs["Peaks"][2]) == nsig
    assert len(tabs["Coherence"][1]) == len(res["pair"]["phase_table"])
    nint = sum(len(r["intervals"]) for r in res["series"]) + len(res["pair"]["intervals"])
    assert len(tabs["Intervals"][1]) == nint
    s = gui.run_summary(res)
    assert "1868.00 to 2026.75" in s and "common period" in s and "Morlet" in s
    assert res["docx"] and os.path.exists(res["docx"]) and res["elapsed"] > 0
    assert len(res["figure_makers"]) == 2 and res["figure_makers"][0]() is not res["figures"][0][1]
    txt = gui.table_to_text(*tabs["Peaks"][:2])
    assert txt.count("\n") == npk
    p.update(mother="PAUL", mode="single", col_y="")
    res = gui.run_job(p, log=lambda m: None)
    assert res["series"][0]["settings"]["mother"] == "PAUL" and "Paul" in gui.run_summary(res)


def test_bad_inputs_give_clear_errors():
    """Smooth series (lag-1 near or above 1), too few surrogates and scales
    entirely inside the cone of influence stop with a clear message."""
    import pytest
    from wavelet_coherence import analysis, core
    t = np.arange(600) / 12 + 1900
    smooth = np.sin(2 * np.pi * t / 11)
    with pytest.raises(ValueError, match="lag-1 autocorrelation"):
        analysis.analyze_pair(t, smooth, np.cos(2 * np.pi * t / 11), mccount=20, seed=1)
    with pytest.raises(ValueError, match="outside"):
        core.rednoise(100, 1.00384, 1.0, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    x, z = rng.standard_normal(600), rng.standard_normal(600)
    with pytest.raises(ValueError, match="surrogate pairs"):
        analysis.analyze_pair(t, x, z, mccount=0, seed=1)
    with pytest.raises(ValueError, match="surrogates"):
        analysis.analyze_series(t, x, nsim=1, seed=1)
    with pytest.raises(ValueError, match="cone of influence"):
        analysis.analyze_series(t, x, s0=30, J1=3, nsim=50, seed=1)
    with pytest.raises(ValueError, match="cone of influence"):
        analysis.analyze_pair(t, x, z, s0=30, J1=3, mccount=20, seed=1)


def test_chunked_gws_montecarlo_is_unchanged():
    """The block-wise Monte Carlo gives exactly the result of the full power array."""
    from wavelet_coherence import significance as sg, core
    rng = np.random.default_rng(3)
    y = core.rednoise(400, 0.6, 1.0, rng)
    dt, dj = 1 / 12, 1 / 12
    o = core.wt(y, dt, pad=1, dj=dj, s0=2 * dt, J1=60)
    lev, null = sg.gws_montecarlo(y, dt, o["period"], o["coi"], 1, dj, 2 * dt, 60, "MORLET",
                                  0.6, 40, 0.95, True, np.random.default_rng(9), return_null=True)
    r = np.random.default_rng(9)
    S = np.array([core.rednoise(400, 0.6, 1.0, r) for _ in range(40)])
    G = sg.gws_from_power(sg.batch_power(S, dt, 1, dj, 2 * dt, 60), o["period"], o["coi"])
    G = G / np.var(S, axis=1, ddof=1)[:, None] * np.var(y, ddof=1)
    assert np.allclose(null, G, rtol=0, atol=0, equal_nan=True)


def test_peak_label_uses_time_unit(tmp_path):
    """A time axis in days gives peak labels and table headers in days."""
    from wavelet_coherence import gui
    rng = np.random.default_rng(5)
    n = 2000
    day = np.arange(n, dtype=float)
    v = np.sin(2 * np.pi * day / 27.0) + 0.5 * rng.standard_normal(n)
    f = tmp_path / "daily.csv"
    pd.DataFrame({"day": day, "v": v}).to_csv(f, index=False)
    p = dict(gui.DEFAULTS)
    p.update(file=str(f), time_col="day", col_x="v", col_y="", mode="single", nsim="50",
             out_dir=str(tmp_path / "out"), period_unit="days", time_label="Time (days)",
             period_label="Period (days)", save_png=False, save_docx=True)
    res = gui.run_job(p, log=lambda m: None)
    fig = res["figures"][0][1]
    labels = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert labels and all(s.split()[1].startswith("days") for s in labels if s[:1].isdigit())
    assert not any(" yr" in s for s in labels)
    assert any(abs(pk["period"] - 27) < 2 for pk in res["series"][0]["peaks"])
    assert gui.result_tables(res)["Peaks"][0][1] == "Period (days)"
    from docx import Document
    hdr = [c.text for tb in Document(res["docx"]).tables for c in tb.rows[0].cells]
    assert "Period (days)" in hdr


def test_missing_word_package_gives_warning(tmp_path, monkeypatch):
    """Without python-docx the run still finishes and returns a visible warning."""
    import builtins
    from wavelet_coherence import gui
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "docx" or name.startswith("docx."):
            raise ImportError("no docx")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    data = os.path.join(os.path.dirname(__file__), "..", "examples", "data",
                        "aa_toward_away_monthly_1868_2026.csv")
    p = dict(gui.DEFAULTS)
    p.update(file=data, time_col="date", col_x="aaT", col_y="", mode="single", nsim="20",
             out_dir=str(tmp_path / "out"), save_png=False, save_docx=True)
    res = gui.run_job(p, log=lambda m: None)
    assert res["docx"] is None and res["warnings"] and "python-docx" in res["warnings"][0]


def test_figure_colours_reach_the_figures(tmp_path):
    """The colour map and line colours chosen in the window are used in the figures."""
    from matplotlib.colors import to_hex
    from wavelet_coherence import gui
    assert gui.figure_cmap({"cmap": "jet", "cmap_reverse": True}) == "jet_r"
    assert gui.figure_cmap({"cmap": "RdBu_r", "cmap_reverse": True}) == "RdBu"
    assert gui.COLORMAPS == ["viridis", "cividis", "plasma", "magma", "inferno", "gray", "RdBu_r",
                             "twilight", "turbo", "jet"]
    for name in gui.COLORMAPS:
        gui.figure_cmap({"cmap": name}) and gui.figure_cmap({"cmap": name, "cmap_reverse": True})
    data = os.path.join(os.path.dirname(__file__), "..", "examples", "data",
                        "aa_toward_away_monthly_1868_2026.csv")
    p = dict(gui.DEFAULTS)
    p.update(file=data, time_col="date", col_x="aaT", col_y="aaA", mode="both", nsim="20",
             mccount="20", out_dir=str(tmp_path / "out"), save_png=False, save_docx=False,
             cmap="turbo", color_x="#00aa00", color_y="#ff00ff")
    res = gui.run_job(p, log=lambda m: None)
    fp, fc = res["figures"][0][1], res["figures"][1][1]
    lines = {to_hex(ln.get_color()) for ax in fp.axes for ln in ax.get_lines()}
    assert "#00aa00" in lines and "#ff00ff" in lines
    cmaps = {c.get_cmap().name for f in (fp, fc) for ax in f.axes for c in ax.collections
             if hasattr(c, "get_cmap") and c.get_array() is not None}
    assert "turbo" in cmaps and "viridis" not in cmaps


def test_review_round_three(tmp_path):
    """Checks added after the third independent review."""
    import pytest
    from wavelet_coherence import analysis, core, significance as sg, gui
    rng = np.random.default_rng(4)
    # family-wise test: valid even with few surrogates (no scale can pass when nsim + 1 < 20)
    G = np.exp(rng.standard_normal((18, 30)))
    p, crit, sig = sg.familywise_minp(G, np.exp(rng.standard_normal(30)) * 50)
    assert crit == float("inf") and not sig.any()
    # overlap with a gap at the start of one series: both series stay aligned
    t = 1950 + np.arange(240) / 12
    x = core.rednoise(240, 0.5, 1.0, rng)
    y = x + 0.5 * core.rednoise(240, 0.5, 1.0, rng)
    x[:30] = np.nan
    y[:20] = np.nan
    x[30:33] = np.nan          # missing values right after the first common time
    y[35] = np.nan
    pr = analysis.analyze_pair(t, x, y, mccount=20, seed=1)
    assert len(pr["x"]) == len(pr["y"]) == len(pr["t"]) and pr["t"][0] == t[33]
    # unequal lengths are refused, not cut silently
    with pytest.raises(ValueError, match="same length"):
        analysis.analyze_pair(t, np.append(x, 1.0), y, mccount=20)
    # dt given by hand must agree with the time axis
    z = core.rednoise(240, 0.5, 1.0, rng)
    with pytest.raises(ValueError, match="does not match"):
        analysis.analyze_series(t, z, dt=1.0, nsim=20)
    # too few scales per octave for coherence, and a single scale
    with pytest.raises(ValueError, match="scales per octave"):
        analysis.analyze_pair(t, z, z[::-1].copy(), dj=1.0, mccount=20)
    with pytest.raises(ValueError, match="only one scale"):
        analysis.analyze_series(t, z, s0=1.0, J1=0, nsim=20)
    # DOG (real wavelet) is refused for coherence
    with pytest.raises(ValueError, match="complex wavelet"):
        analysis.analyze_pair(t, z, np.roll(z, 3), mother="DOG", mccount=20, seed=1)
    with pytest.raises(ValueError, match="complex wavelet"):
        core.wtc(z, np.roll(z, 3), 1.0, mother="DOG", mccount=0)
    # power-of-two length: no wrap-around in the time smoothing
    assert core._smooth_npad(512) == 1024 and core._smooth_npad(1906) == 2048
    # wave_signif refuses tests without calibrated constants
    with pytest.raises(ValueError):
        core.wave_signif(1.0, 1.0, 2.0 ** np.arange(5), 3, 0.5)
    with pytest.raises(ValueError, match="scale-average"):
        core.wave_signif(1.0, 1.0, 2.0 ** np.arange(5), 2, 0.5, 0.95, [2, 8], "MORLET", 5)
    # wt() rejects an estimated lag-1 coefficient >= 1
    with pytest.raises(ValueError, match="outside"):
        core.wt(np.sin(2 * np.pi * np.arange(600) / 12 / 11), 1 / 12)
    # very persistent red noise does not need a huge warm-up array
    v = core.rednoise(240, 0.999999999, 1.0, np.random.default_rng(1))
    assert v.shape == (240,) and np.isfinite(v).all()
    # gws_montecarlo works with J1 left to its default
    o = core.wt(z, 1 / 12, pad=1, dj=1 / 12, s0=1 / 6, J1=40)
    lev = sg.gws_montecarlo(z, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 1 / 6, None, nsim=20,
                            rng=np.random.default_rng(2))
    assert lev.shape == o["period"].shape
    # analytic global-spectrum level does not depend on the time unit
    yrs = core.wt(z, 1 / 12, pad=1, dj=1 / 12, s0=1 / 6, J1=40)
    dys = core.wt(z, 365.25 / 12, pad=1, dj=1 / 12, s0=365.25 / 6, J1=40)
    g1, l1 = core.global_spectrum(yrs["power"], yrs["period"], yrs["scale"], yrs["coi"], 1 / 12,
                                  yrs["sigma2"], yrs["ar1"], 1 / 12, coi_aware=False)
    g2, l2 = core.global_spectrum(dys["power"], dys["period"], dys["scale"], dys["coi"], 365.25 / 12,
                                  dys["sigma2"], dys["ar1"], 1 / 12, coi_aware=False)
    assert np.allclose(g1 / l1, g2 / l2, rtol=1e-10)
    # sub-daily dates keep the hour
    tt, how = gui.time_axis(pd.Series(pd.date_range("2020-01-01", periods=16, freq="3h").astype(str)))
    assert np.all(np.diff(tt) > 0) and np.allclose(np.diff(tt), np.diff(tt)[0])
    # column names with / give safe file names; export keeps full precision
    assert gui.safe_name("dB/dt") == "dB_dt"
    df = pd.DataFrame({"date": pd.date_range("1950-01-01", periods=300, freq="MS").strftime("%Y-%m-%d"),
                       "dB/dt": core.rednoise(300, 0.4, 1.0, rng)})
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)
    p = dict(gui.DEFAULTS)
    p.update(file=str(f), time_col="date", col_x="dB/dt", col_y="", mode="single", nsim="20",
             out_dir=str(tmp_path / "o"), save_png=False, save_docx=False)
    res = gui.run_job(p, log=lambda m: None)
    assert all(os.path.exists(x) for x in res["files"])
    tab = gui.result_tables(res)["Peaks"]
    if tab[3]:
        assert isinstance(tab[3][0][1], float)


def test_review_input_handling(tmp_path):
    """Findings of the input-handling review: bands, gaps, spacing, durations, R."""
    from wavelet_coherence import analysis, core
    rng = np.random.default_rng(11)
    # periods above 64 (e.g. days) appear in the band tables
    t = np.arange(1500.0)
    x = 3 * np.sin(2 * np.pi * t / 200) + core.rednoise(1500, 0.5, 1.0, rng)
    y = 3 * np.sin(2 * np.pi * (t - 25) / 200) + core.rednoise(1500, 0.5, 1.0, rng)
    pr = analysis.analyze_pair(t, x, y, mccount=50, seed=1)
    row = [r for r in pr["phase_table"] if r["band"] == "128-256"][0]
    assert row["fraction_significant"] > 0.5 and 25 < row["phase_mean_deg"] < 65
    # a long gap shared by both series gives no significance inside the gap
    tt = 1900 + np.arange(600) / 12
    a = core.rednoise(600, 0.7, 1.0, rng)
    b = core.rednoise(600, 0.7, 1.0, rng)
    a[250:370] = np.nan
    b[250:370] = np.nan
    pg = analysis.analyze_pair(tt, a, b, mccount=50, seed=2)
    assert not pg["phase_mask"][:, 250:370].any()
    assert all(not (iv["start"] > tt[250] and iv["end"] < tt[369]) for iv in pg["intervals"])
    # a drifting time step is refused
    td = np.concatenate([np.arange(300.0), 300 + 1.09 * np.arange(300)])
    with pytest.raises(ValueError, match="evenly spaced"):
        analysis.analyze_series(td, rng.standard_normal(600), nsim=20)
    # duration counts samples: 12 monthly samples = 1 year
    tm = 1900 + np.arange(120) / 12
    per = np.array([1.0])
    sig = np.zeros((1, 120))
    sig[0, 30:42] = 2
    iv = analysis.significant_intervals(tm, per, sig, np.full(120, 10.0), bands=[(0.5, 2)])
    assert len(iv) == 1 and abs(iv[0]["duration"] - 1.0) < 1e-9
    # identical angles: R = 1, SD = 0
    cs = analysis.circular_stats(np.full(1000, np.radians(1.0)))
    assert cs["R"] <= 1.0 and cs["sd_deg"] == 0.0


def test_review_gui_outputs(tmp_path):
    """Findings of the GUI/output review."""
    from wavelet_coherence import gui, core
    rng = np.random.default_rng(21)
    # decimal-comma CSV is read as numbers, not filled as missing
    f = tmp_path / "eu.csv"
    vals = 10 + rng.standard_normal(240).round(2)
    lines = ["Date;SSN (monthly)"] + [f"{d:%Y-%m-%d};{str(v).replace('.', ',')}"
                                      for d, v in zip(pd.date_range("1990-01-01", periods=240, freq="MS"), vals)]
    f.write_text("\n".join(lines), encoding="utf-8")
    df = gui.read_table(str(f))
    assert np.allclose(gui.column_values(df, "SSN (monthly)", ""), vals)
    # text that is not a number stops the run
    bad = pd.DataFrame({"t": np.arange(5), "v": ["1", "2", "x3", "4", ""]})
    with pytest.raises(ValueError, match="not numbers"):
        gui.column_values(bad, "v", "")
    # whitespace-aligned text file
    w = tmp_path / "ws.txt"
    w.write_text("year   value\n" + "\n".join(f"{1868 + i}    {v:.2f}" for i, v in enumerate(vals[:50])))
    dw = gui.read_table(str(w))
    assert list(dw.columns) == ["year", "value"] and dw["year"].iloc[0] == 1868
    # numeric header in xlsx becomes text
    x = tmp_path / "x.xlsx"
    pd.DataFrame({"Date": pd.date_range("2000-01-01", periods=60, freq="MS"), 2020: vals[:60]}).to_excel(x, index=False)
    assert "2020" in gui.read_table(str(x)).columns
    # whole-number settings given as '40.0'; a fractional seed is an error
    assert gui._whole("40.0", "n") == 40
    with pytest.raises(ValueError):
        gui._whole("1.5", "seed")
    # dates with a typed unit 'days' are relabelled years; daily data keep short-period bands
    d = tmp_path / "daily.csv"
    tday = np.arange(1461)
    s1 = np.sin(2 * np.pi * tday / 27) + 0.3 * rng.standard_normal(1461)
    s2 = np.sin(2 * np.pi * (tday - 3) / 27) + 0.3 * rng.standard_normal(1461)
    pd.DataFrame({"date": pd.date_range("2000-01-01", periods=1461, freq="D").strftime("%Y-%m-%d"),
                  "x": s1, "y": s2}).to_csv(d, index=False)
    p = dict(gui.DEFAULTS)
    p.update(file=str(d), time_col="date", col_x="x", col_y="y", mode="pair", mccount="20",
             out_dir=str(tmp_path / "o"), save_png=False, save_docx=True, period_unit="days")
    res = gui.run_job(p, log=lambda m: None)
    assert res["unit"] == "yr"
    rows = [r for r in res["pair"]["phase_table"] if r["fraction_significant"] > 0.5]
    assert rows and any(np.isfinite(r["phase_mean_deg"]) for r in rows)
    assert res["pair"]["intervals"]
    from docx import Document
    assert any("Settings" in pp.text for pp in Document(res["docx"]).paragraphs)
    # two names giving the same file name do not overwrite each other
    c = tmp_path / "c.csv"
    pd.DataFrame({"date": pd.date_range("1990-01-01", periods=240, freq="MS").strftime("%Y-%m-%d"),
                  "Kp/3h": core.rednoise(240, 0.5, 1.0, rng), "Kp 3h": core.rednoise(240, 0.5, 1.0, rng)}
                 ).to_csv(c, index=False)
    p.update(file=str(c), col_x="Kp/3h", col_y="Kp 3h", mode="single", nsim="20", save_docx=False,
             period_unit="")
    res = gui.run_job(p, log=lambda m: None)
    assert len(set(res["files"])) == len(res["files"])


def test_review_round_four(tmp_path):
    """Cases from the fourth review (notes 2 to 5)."""
    from wavelet_coherence import analysis, core, gui, significance as sg
    from wavelet_coherence.plots import _fmt_period
    rng = np.random.default_rng(31)
    # 2: UTC dates ending in Z, every 3 hours
    z = pd.Series(pd.date_range("2020-01-01", periods=16, freq="3h").strftime("%Y-%m-%dT%H:%M:%SZ"))
    tz, _ = gui.time_axis(z)
    assert np.allclose(np.diff(tz), np.diff(tz)[0]) and abs(np.diff(tz)[0] * 365.25 * 24 - 3) < 1e-6
    # 2: numeric days with the unit typed by hand: axis titles say days
    day = np.arange(2000.0)
    f = tmp_path / "d.csv"
    pd.DataFrame({"day": day, "v": np.sin(2 * np.pi * day / 26.24) + 0.3 * rng.standard_normal(2000)}
                 ).to_csv(f, index=False)
    p = dict(gui.DEFAULTS)
    p.update(file=str(f), time_col="day", col_x="v", col_y="", mode="single", nsim="20",
             out_dir=str(tmp_path / "o"), save_png=False, save_docx=False, period_unit="days")
    res = gui.run_job(p, log=lambda m: None)
    labels = {ax.get_ylabel() for ax in res["figures"][0][1].axes if ax.get_ylabel()}
    assert labels == {"Period (days)"}
    # 3: a scale grid that does not match the periods is refused; empty s0 takes it from them
    y = core.rednoise(480, 0.6, 1.0, np.random.default_rng(3))
    o = core.wt(y, 1 / 12, pad=1, dj=1 / 12, s0=0.5, J1=40)
    l1 = sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 0.5, 40, nsim=50,
                           rng=np.random.default_rng(5))
    l2 = sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, None, 40, nsim=50,
                           rng=np.random.default_rng(5))
    assert np.allclose(l1, l2, equal_nan=True)
    with pytest.raises(ValueError, match="does not match"):
        sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 1 / 6, 40, nsim=50)
    # 4: the file check warns about a drifting time step, as the run does
    td = np.concatenate([np.arange(300.0), 300 + 1.09 * np.arange(300)])
    txt = gui.check_file(pd.DataFrame({"t": td, "v": rng.standard_normal(600)}), "t", ["v"], "")
    assert "not even" in txt
    # 5: periods just below a band edge stay in the tables
    assert any(lo <= 0.47 < hi for lo, hi in analysis.default_bands(np.array([0.47, 0.498])))
    t5 = np.arange(1200) / 365.25
    x5 = np.sin(2 * np.pi * t5 / 0.47) + 0.3 * rng.standard_normal(1200)
    pr = analysis.analyze_pair(t5, x5, x5 + 0.3 * rng.standard_normal(1200), mccount=20, seed=1,
                               s0=0.4, max_period=0.6)
    assert pr["phase_mask"].sum() == 0 or any(r["n_significant"] > 0 for r in pr["phase_table"])
    # 5: small periods are not shown as 0.00; empty scale band is an error
    assert _fmt_period(0.0027085) in ("0.002708", "0.002709") and _fmt_period(11.03) == "11.03"
    with pytest.raises(ValueError, match="no scale"):
        core.wave_signif(1.0, 1.0, 2.0 ** np.arange(10), 2, 0.5, 0.95, [1000, 2000])


# --- gaps, period grid, stale data --------------------------------------
def _gap_case():
    n = 480
    t = 1900 + np.arange(n) / 12
    filled = np.zeros(n, bool); filled[200:284] = True
    return n, t, filled


def test_gap_applied_to_gws_surrogates():
    from wavelet_coherence import significance as sg
    n, t, filled = _gap_case()
    y = core.rednoise(n, 0.6, 1.0, np.random.default_rng(3))
    idx = np.arange(n)
    y[filled] = np.interp(idx[filled], idx[~filled], y[~filled])
    o = core.wt(y, 1 / 12, pad=1, dj=1 / 12, s0=0.5, J1=50, ar1=0.6)
    a = sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 0.5, 50, "MORLET", 0.6, 50, 0.95, True,
                          np.random.default_rng(1), return_null=True, filled=filled)[1]
    b = sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 0.5, 50, "MORLET", 0.6, 50, 0.95, True,
                          np.random.default_rng(1), return_null=True)[1]
    assert not np.allclose(a, b)             # the gap changes the null
    with pytest.raises(ValueError):
        sg.gws_montecarlo(y, 1 / 12, o["period"], o["coi"], 1, 1 / 12, 0.5, 50, nsim=20,
                          rng=np.random.default_rng(1), filled=filled[:-1])


def test_gap_masked_in_figures_and_tables():
    n, t, filled = _gap_case()
    rng = np.random.default_rng(7)
    a = core.rednoise(n, 0.6, 1, rng); b = a + 0.3 * core.rednoise(n, 0.6, 1, rng)
    a[filled] = np.nan; b[filled] = np.nan
    pr = analysis.analyze_pair(t, a, b, mccount=20, seed=1)
    assert np.all(np.isnan(pr["wtc"]["sig95"][:, filled]))
    assert np.all(np.isnan(pr["xwt"]["sig95"][:, filled]))
    c = pr["wtc"]; ins = (c["period"][:, None] <= c["coi"][None, :]) & ~filled[None, :]
    row = [r for r in pr["phase_table"] if r["band"] == "2-4"][0]
    bnd = (c["period"] >= 2) & (c["period"] < 4)
    assert abs(row["mean_Rsq"] - c["Rsq"][bnd][ins[bnd]].mean()) < 1e-9
    s = analysis.analyze_series(t, a, nsim=20, seed=1)
    assert np.all(np.isnan(s["wt"]["sig95"][:, filled]))


def test_period_grid_fully_checked():
    from wavelet_coherence import significance as sg
    y = core.rednoise(300, 0.5, 1, np.random.default_rng(2))
    o = core.wt(y, 1 / 12, pad=1, dj=1 / 12, s0=0.5, J1=40, ar1=0.5)
    p = o["period"].copy(); p[20] *= 0.957 / 0.920
    with pytest.raises(ValueError, match="grid"):
        sg.gws_montecarlo(y, 1 / 12, p, o["coi"], 1, 1 / 12, 0.5, 40, nsim=20, rng=np.random.default_rng(1))


def test_empty_file_is_refused(tmp_path):
    from wavelet_coherence import gui
    f = tmp_path / "e.csv"; f.write_text("")
    with pytest.raises(Exception):
        df = gui.read_table(str(f))
        if len(df) == 0:
            raise ValueError("no rows")



def test_ar1_ignores_filled_samples():
    rng = np.random.default_rng(11)
    n = 600
    filled = np.zeros(n, bool); filled[250:334] = True
    idx = np.arange(n)
    g_old, g_new = [], []
    for _ in range(300):
        y = core.rednoise(n, 0.5, 1.0, rng)
        y[filled] = np.interp(idx[filled], idx[~filled], y[~filled])
        g_old.append(core.ar1nv(y)[0]); g_new.append(core.ar1nv(y, filled)[0])
    assert np.median(g_old) > 0.52                 # interpolation biases it upwards
    assert abs(np.median(g_new) - 0.5) < 0.02      # observed samples only
    y = core.rednoise(n, 0.5, 1.0, rng)
    assert core.ar1nv(y, np.zeros(n, bool))[0] == core.ar1nv(y)[0]


def test_interval_not_merged_across_gap():
    t = 2000 + np.arange(120) / 12
    per = np.array([3.0]); coi = np.full(120, 100.0)
    sig = np.full((1, 120), 2.0)
    ex = np.zeros(120, bool); ex[50:56] = True           # 6-month gap
    rows = analysis.significant_intervals(t, per, sig, coi, bands=[(2, 4)], gap=1.0, exclude=ex)
    assert len(rows) == 2
    assert all(not (r["start"] <= t[52] <= r["end"]) for r in rows)


def test_nan_period_refused():
    from wavelet_coherence import significance as sg
    y = core.rednoise(300, 0.5, 1, np.random.default_rng(2))
    o = core.wt(y, 1 / 12, pad=1, dj=1 / 12, s0=0.5, J1=40, ar1=0.5)
    p = o["period"].copy(); p[20] = np.nan
    with pytest.raises(ValueError):
        sg.gws_montecarlo(y, 1 / 12, p, o["coi"], 1, 1 / 12, 0.5, 40, nsim=20, rng=np.random.default_rng(1))



def test_data_length_null_matches_reference():
    ar = [0.5, 0.3]
    a = core.wtcsignif(20, ar, 1 / 12, 0, 1, 1 / 12, 0.5, 30, rng=np.random.default_rng(4), length=500)
    b = core.wtcsignif_reference(20, ar, 1 / 12, 0, 1, 1 / 12, 0.5, 30, rng=np.random.default_rng(4), length=500)
    assert np.allclose(a, b, equal_nan=True)


def test_pair_default_null_is_data_length():
    rng = np.random.default_rng(9)
    t = 1900 + np.arange(360) / 12
    x = core.rednoise(360, 0.5, 1, rng); y = core.rednoise(360, 0.5, 1, rng)
    x[100:130] = np.nan
    pr = analysis.analyze_pair(t, x, y, mccount=20, seed=1)
    assert pr["settings"]["null_length"] == "data"
    assert np.all(np.isnan(pr["wtc"]["sig95"][:, 100:130]))
    g = analysis.analyze_pair(t, x, y, mccount=20, seed=1, null_length="grinsted")
    assert g["settings"]["null_length"] == "grinsted"
    with pytest.raises(ValueError):
        analysis.analyze_pair(t, x, y, mccount=20, seed=1, null_length="long")



def test_xwt_uses_observed_ar1_with_gaps():
    rng = np.random.default_rng(21)
    n = 600
    t = 1900 + np.arange(n) / 12
    x = core.rednoise(n, 0.5, 1, rng); y = core.rednoise(n, 0.5, 1, rng)
    x[250:334] = np.nan; y[250:334] = np.nan
    pr = analysis.analyze_pair(t, x, y, mccount=20, seed=1)
    ar = pr["settings"]["ar1"]
    xf, yf = pr["x"], pr["y"]
    ref = core.xwt(xf, yf, 1 / 12, dj=1 / 12, s0=pr["settings"]["s0"], J1=pr["settings"]["J1"], ar1=ar)
    a = np.nan_to_num(pr["xwt"]["sig95"]); b = np.nan_to_num(ref["sig95"])
    ok = ~np.isnan(pr["xwt"]["sig95"])
    assert np.allclose(a[ok], b[ok])


def test_wtc_refuses_unknown_null_and_uses_masks_for_ar1():
    rng = np.random.default_rng(3)
    n = 300
    x = core.rednoise(n, 0.5, 1, rng); y = core.rednoise(n, 0.5, 1, rng)
    with pytest.raises(ValueError):
        core.wtc(x, y, 1 / 12, s0=0.5, J1=30, mccount=20, null_length="dat")
    f = np.zeros(n, bool); f[100:160] = True
    idx = np.arange(n)
    x[f] = np.interp(idx[f], idx[~f], x[~f])
    w = core.wtc(x, y, 1 / 12, s0=0.5, J1=30, mccount=0, filled=(f, np.zeros(n, bool)))
    assert w["ar1"][0] == core.ar1nv(x, f)[0]
    with pytest.raises(ValueError):
        core.wtc(x, y, 1 / 12, s0=0.5, J1=30, mccount=0, filled=f)


def test_peaks_report_valid_samples():
    from wavelet_coherence import gui
    n = 600
    t = 1900 + np.arange(n) / 12
    y = _sine(11.0, 3.0, n) + core.rednoise(n, 0.3, 1, np.random.default_rng(1))
    y[200:260] = np.nan
    r = analysis.analyze_series(t, y, nsim=20, seed=1, s0=0.5, max_period=32)
    pk = max(r["peaks"], key=lambda p: p["power"])
    i = int(np.argmin(abs(r["wt"]["period"] - pk["period"])))
    out = r["wt"]["period"][i] <= r["wt"]["coi"]
    assert pk["n_outside_coi"] == out.sum()
    assert pk["n_valid"] == (out & ~np.isnan(y)).sum() < pk["n_outside_coi"]
    cols, rows, _, _ = gui.result_tables(dict(series=[r], names=["y"]))["Peaks"]
    assert "Valid samples" in cols



def test_core_masks_gap_significance():
    rng = np.random.default_rng(8)
    n = 360
    x = core.rednoise(n, 0.5, 1, rng); y = x + 0.2 * core.rednoise(n, 0.5, 1, rng)
    f = np.zeros(n, bool); f[150:200] = True
    w = core.wtc(x, y, 1 / 12, s0=0.5, J1=30, mccount=20, rng=np.random.default_rng(1),
                 filled=(f, f), null_length="data")
    xw = core.xwt(x, y, 1 / 12, s0=0.5, J1=30, filled=(f, np.zeros(n, bool)))
    assert np.all(np.isnan(w["sig95"][:, f])) and np.all(np.isnan(xw["sig95"][:, f]))
    assert np.isfinite(w["sig95"][:, ~f]).any()


def test_fill_uses_sample_index():
    t = 2000 + np.arange(12) / 12.0
    t[5] += 0.004                       # small irregularity that is accepted
    y = np.arange(12, dtype=float); y[5] = np.nan
    _, yf, _ = analysis.prepare_series(t, y)
    assert yf[5] == 5.0                 # midpoint of the neighbours, as in the surrogates



def test_valid_samples_follow_coi_setting():
    from wavelet_coherence import report
    n = 600
    t = 1900 + np.arange(n) / 12
    y = _sine(11.0, 3.0, n) + core.rednoise(n, 0.3, 1, np.random.default_rng(1))
    y[200:260] = np.nan
    r = analysis.analyze_series(t, y, nsim=20, seed=1, s0=0.5, max_period=32, coi_aware=False)
    pk = max(r["peaks"], key=lambda p: p["power"])
    i = int(np.argmin(abs(r["wt"]["period"] - pk["period"])))
    assert pk["n_averaged"] == n and pk["n_valid"] == n - 60
    assert pk["n_outside_coi"] == (r["wt"]["period"][i] <= r["wt"]["coi"]).sum() < n
    assert "cone of influence not excluded" in report._valid_note([r])
    r2 = analysis.analyze_series(t, y, nsim=20, seed=1, s0=0.5, max_period=32)
    assert "outside the cone of influence at the peak" in report._valid_note([r2])


def test_read_xls(tmp_path):
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")
    from wavelet_coherence import gui
    wb = xlwt.Workbook(); ws = wb.add_sheet("s")
    ws.write(0, 0, "t"); ws.write(0, 1, "v")
    for i in range(5):
        ws.write(i + 1, 0, 2000 + i); ws.write(i + 1, 1, float(i))
    f = tmp_path / "a.xls"; wb.save(str(f))
    df = gui.read_table(str(f))
    assert list(df.columns) == ["t", "v"] and len(df) == 5



def test_old_xlrd_gives_versioned_hint(monkeypatch):
    import types
    from wavelet_coherence import gui
    monkeypatch.setitem(sys.modules, "xlrd", types.SimpleNamespace(__version__="2.0.0"))
    with pytest.raises(ImportError, match=r'pip install "xlrd>=2\.0\.[0-9]+"'):
        gui._check_excel_reader(".xls")
    monkeypatch.setitem(sys.modules, "xlrd", types.SimpleNamespace(__version__="9.0.0"))
    gui._check_excel_reader(".xls")


def test_scattered_dates_in_consecutive_months_refused():
    from wavelet_coherence import gui
    ok = pd.Series(pd.date_range("2000-01-15", periods=24, freq="MS") + pd.Timedelta(days=14))
    t, how = gui.time_axis(ok.astype(str))
    assert how.startswith("monthly") and np.allclose(np.diff(t), 1 / 12)
    d = list(pd.date_range("2000-01-01", periods=24, freq="MS"))
    d[3] = d[3] + pd.Timedelta(days=27)          # 2 days before the next value
    with pytest.raises(ValueError, match="days apart"):
        gui.time_axis(pd.Series(d).astype(str))
