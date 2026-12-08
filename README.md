# Wavelet Coherence Toolkit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24845848.svg)](https://doi.org/10.5281/zenodo.24845848)

Wavelet power, cross-wavelet and wavelet coherence analysis with significance testing in Python.

A Python package for the continuous wavelet transform, the global wavelet
spectrum, the cross-wavelet transform and wavelet coherence of evenly sampled
time series. It is a port of the methods of Torrence and Compo (1998) and
Grinsted et al. (2004), with these additions:

- a Monte Carlo significance test for the global wavelet spectrum (AR(1)
  surrogates with the same length, lag-1 coefficient and cone-of-influence
  rule as the data), with the analytic chi-square test kept as an option;
- per-scale Monte Carlo p-values and a family-wise test for the global
  spectrum, which accounts for testing many scales at once;
- one rule for picking peaks of the global spectrum;
- phase (circular mean and circular standard deviation) computed only where
  the coherence is significant and outside the cone of influence;
- a report of missing values and how they were filled;
- tables in CSV and JSON, and figures.

The numerical core reproduces the wavelet code of the analysis pipeline of
the study "Toward-Away Differences of Geomagnetic Activity over 1868-2026"
exactly (zero difference in power, significance, global spectrum and
coherence for the same inputs and settings, with `null_length="grinsted"`
for the coherence test; the default data-length surrogates differ slightly at
the longest periods, see "Limits of the significance tests").

## Installation

Python 3.10 or newer.

```
python -m pip install -r requirements.txt
```

This installs numpy, scipy, pandas, matplotlib, openpyxl and xlrd (Excel
input, .xlsx and .xls) and python-docx (Word tables). Or, to install the package itself with the same
dependencies:

```
python -m pip install .
```

On Windows, double-clicking `Start_Wavelet_GUI.bat` is enough: it installs
any missing or too old package from `requirements.txt` (checked by
`python -m wavelet_coherence._deps`) and then opens the window.

## Quick start

```python
import numpy as np
from wavelet_coherence import analyze_series, analyze_pair, save_tables
from wavelet_coherence.plots import plot_series, plot_pair

# t: time (e.g. decimal years), evenly spaced; x, y: values (NaN = missing)
rx = analyze_series(t, x, dj=1/12, s0=0.5, max_period=64, nsim=1000, seed=1)
pair = analyze_pair(t, x, y, dj=1/12, s0=0.5, max_period=64, mccount=1000, seed=1)

print(rx["input_report"])   # missing values and how they were filled
print(rx["peaks"])          # peaks of the global spectrum
print(pair["phase_table"])  # coherence and phase by period band

save_tables(rx, "x")        # x_peaks.csv, x_gws.csv, x_intervals.csv, x_summary.json

from wavelet_coherence.report import write_word_report   # needs python-docx
write_word_report("tables.docx", series=[rx], names=["x"], pair=pair, pair_names=("x", "y"))
plot_series(rx, names=["x"], fname="x_wavelet.png")
plot_pair(pair, names=("x", "y"), fname="x_y_coherence.png")
```

A complete example with real data is in `examples/example_aa.py`. It analyzes
the monthly means of the geomagnetic aa index on toward and away days of the
heliospheric magnetic field, 1868-2026 (`examples/data`), with the settings
of Figure 1 of the source study, and writes the figures and tables to
`examples/output`:

```
python examples/example_aa.py
```

Expected peaks (8 % rule, periods of at least 0.8 yr): aaT 0.98, 5.21, 11.03,
22.06, 35.02 and 46.75 yr; aaA 1.03, 4.38, 11.03 and 46.75 yr. The peaks near
1 and 11 yr are significant in both series and stay significant after the
family-wise test. The 46.75-yr peak passes the test at its own scale in aaT
only (ratio 1.18; aaA 0.99) and does not pass the family-wise test.

## Desktop window

A window for running the analyses without writing code (needs only the
standard tkinter library):

```
python -m wavelet_coherence.gui
```

On Windows you can also double-click `Start_Wavelet_GUI.bat`. The window has
four tabs:

1. Data: choose a .csv, .txt, .xlsx or .xls file (first row = column names),
   the time column (numbers or dates; one date per month becomes an exact
   monthly step only when the dates are 25-35 days apart, e.g. monthly means
   on a fixed day; scattered dates are refused), one or
   two series, an optional missing-value code, and the analysis. "Check file"
   reports the time step and missing values.
2. Settings: scales, significance tests, number of surrogates, random seed,
   peak rule and figure labels. Hover over a box for a short explanation.
3. Output: output folder, file prefix, PNG and/or PDF figures, and the result
   tables in a Word file (needs `python-docx`). Each run is saved in its own
   folder named with the date and time, so earlier runs are kept.
4. Results: the figures (with zoom and save) and a table of peaks and of
   coherence and phase by band.

Run starts the analysis in the background; Cancel stops it after the current
step. Settings are remembered between sessions.

## Methods and defaults

| Item | Default | Notes |
|---|---|---|
| Mother wavelet | Morlet, k0 = 6 | Paul and DOG are also available |
| Scale resolution `dj` | 1/12 | 12 scales per octave |
| Smallest scale `s0` | 2 dt | |
| Largest period | one third of the record (n dt / 3) | `max_period`; the period-to-scale factor of the chosen wavelet is used. The low-level routines `wt`, `xwt`, `wtc` keep the rule of Grinsted et al. (2004), largest scale n 0.17 2 dt |
| Zero padding | on | to twice the next power of two, as in Torrence and Compo (1998) |
| Red-noise model | AR(1), lag-1 coefficient estimated from the data (`ar1nv`) | |
| Significance of the wavelet power | analytic chi-square, 95 % | Torrence and Compo (1998) |
| Significance of the global spectrum | Monte Carlo, 1000 AR(1) surrogates, 95 % | `gws_test="analytic"` gives the chi-square test |
| Global spectrum | time average outside the cone of influence | `coi_aware=False` averages over all times |
| Significance of the coherence | Monte Carlo, 1000 AR(1) pairs, 95 % | Grinsted et al. (2004) |
| Peaks of the global spectrum | local maxima at least 8 % of the largest value, period >= 0.8 | `peak_frac`, `peak_pmin` (units of t); the desktop window lists all periods by default, because its time unit need not be years |
| Phase | angle of X conj(Y); positive = x leads y | statistics only in significant regions outside the cone of influence; arrows as in Grinsted et al. (2004): right = in phase, left = anti-phase, down = x leads y by 90 degrees |
| Missing values | linear interpolation, reported | `max_gap` sets the longest run allowed |

### Testing many scales at once

The 95 % level of the global spectrum is a test at each scale separately.
Because the spectrum is tested at many scales, pure AR(1) noise shows at least
one "significant" scale in most series: in our test with 100 AR(1) series of
1906 monthly values (lag-1 coefficient 0.5), 84 % showed at least one such
scale, while the false-positive rate per scale was 5.2 %. The peak table
therefore also reports the Monte Carlo p-value of each peak (`p_scale`) and
whether it stays significant after a family-wise test
(`significant_familywise`; maximum of the standardized log spectrum over
scales). In figures, peaks in bold exceed the 95 % level at their own scale,
and an asterisk marks peaks that pass the family-wise test. The colour scale
of the wavelet power is log2(power / variance) (as in Figure 1 of the source
study); pass `units=` (e.g. `"nT$^2$"`) to label the global-spectrum axis.

### Limits of the significance tests

- Significant intervals (tables of times with significant power or
  coherence) use a point-wise 95 % test without correction for testing many
  points: pure red noise also produces some intervals. Isolated short
  intervals should not be interpreted alone.
- The coherence level comes from AR(1) surrogate pairs. By default
  (`null_length="data"`) they have the length of the analysed record and the
  same gaps, so the test is calibrated at all periods. With
  `null_length="grinsted"` they are 6 times the largest scale long, as in
  Grinsted et al. (2004) and their MATLAB code; this reproduces that code but
  is somewhat liberal for the longest periods (above about n dt / 6): in tests
  with independent AR(1) pairs about 8 % of points outside the cone of
  influence were significant instead of 5 %.
- The point-wise test of the wavelet power (contours) is calibrated for the
  Morlet wavelet. With Paul (and slightly with DOG) it is liberal at short
  periods under red noise.
- Coherence and phase need a complex wavelet (Morlet or Paul). DOG is
  refused for coherence.
- Missing values are filled by linear interpolation for the transform.
  The Monte Carlo surrogates of the global spectrum get the same gap and the
  same linear filling, so the global-spectrum test is calibrated for the
  record that was actually analysed. Filled samples are never counted as
  significant: significance contours are removed there, gaps are hatched in
  the figures, and coherence means, phase statistics and intervals exclude
  them, because straight segments in both series would create spurious
  coherence. The coherence surrogates (default data length) get the same
  gaps and filling. Smoothing still spreads a little of the filled segment
  into the edges around a gap; treat values right next to a long gap with
  care.
- The AR(1) coefficient of the red-noise background is estimated from the
  observed samples only (the lag-1 covariance uses pairs of neighbouring
  observed values), because interpolated segments are smooth and would raise
  the coefficient. Without gaps the estimate is that of Grinsted et al.
  (2004).
- Significant intervals are never merged across missing data, so their
  duration contains observed time only.
- The tables of coherence by period band use the bands 0.5-1.25, 1.25-2, 2-4,
  ..., 32-64 (units of t), extended by octaves when the analysed periods
  reach further.

## Differences from the MATLAB toolbox of Grinsted et al. (2004)

The routines `wt`, `xwt`, `wtc`, `wtcsignif`, `smoothwavelet`, `ar1nv`,
`rednoise` and the Torrence and Compo routines `wavelet`, `wave_bases` and
`wave_signif` were checked line by line against
https://github.com/grinsted/wavelet-coherence. The differences are:

- The coherence surrogates have, by default, the length of the record (and
  its gaps); the MATLAB code uses 6 times the largest scale, which is
  available as `null_length="grinsted"` (used in `examples/example_aa.py` to
  reproduce the source study).
- Chi-square quantiles are computed exactly (`scipy.stats.chi2.ppf`) instead
  of by iterative search with tolerance 1e-4.
- `xwt` and `wtc` need two series on the same time axis (the MATLAB code cuts
  them to their overlap).
- The coherence significance is not cached on disk; use `seed` for
  reproducible results.
- Phase arrows are drawn only where the coherence is significant and outside
  the cone of influence (the MATLAB code draws them where R2 >= 0.5).
- The time smoothing of the coherence is padded to twice the record length
  when the length is a power of two (the MATLAB code pads to the next power of
  two, which for such lengths means no padding, so the end of the record
  wraps into its start). For other lengths the result is identical.
- The global-spectrum test, phase statistics, peak rule, gap report and table
  output are additions. The Monte Carlo 95 % level of the global spectrum is
  the order statistic that matches the rank p-value, (1 + number of
  surrogates >= data) / (nsim + 1); an interpolated quantile would make the
  test liberal when nsim is small.

## Validation

Known-answer tests (fast versions are in `tests/`; run `python -m pytest`):

| Test | Result |
|---|---|
| Same numbers as the source study's pipeline (aaT and aaA, 1868-2026, monthly) | largest relative difference 0 |
| Planted periods of 1, 11 and 22 years in AR(1) noise (amplitude 0.5 noise SD, 200 series each) | recovered within 5 % in 100 %, 100 % and 98 % of series |
| False-positive rate per scale of the global-spectrum test, AR(1) noise, lag-1 0.2 / 0.5 / 0.8 (100 series each) | Monte Carlo 5.8 / 5.9 / 4.6 %; analytic 5.4 / 5.6 / 6.8 % |
| Pure AR(1) noise with at least one significant scale | per-scale test 84 % (100 series, lag-1 0.5); family-wise test 2.8 / 2.8 / 3.0 % with 20 / 100 / 500 surrogates (500 / 500 / 200 series of 600 monthly values, lag-1 0.6) |
| Coherence of independent AR(1) pairs (lag-1 0.5, 100 pairs): significant area outside the cone of influence | 5.2 % |
| Planted phase: x leads y by 90 degrees at 11 years (20 pairs) | mean 89.3 degrees, range 79.9-102.1 |
| Independent implementation (pycwt, same zero padding) | largest relative difference of the power 1e-5 |

Tested with Python 3.11, numpy 2.4.6, scipy 1.17.1, pandas 2.3.3 and 3.1.2,
matplotlib 3.11.2, python-docx 1.2.0 and openpyxl 3.1.5.

## How to cite

If you use this code, please cite the software and the method papers:

- Thabet, A. A. (2026). Wavelet Coherence Toolkit: wavelet power, cross-wavelet and wavelet coherence analysis with significance testing in Python (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24845848

The DOI above (10.5281/zenodo.24845848) covers all versions and always
resolves to the latest one; the DOI of version 1.0.0 alone is
10.5281/zenodo.24964847.

The same reference is in `CITATION.cff`.

Method papers:

- Torrence, C., and Compo, G. P. (1998). A practical guide to wavelet
  analysis. Bulletin of the American Meteorological Society, 79, 61-78.
  https://doi.org/10.1175/1520-0477(1998)079<0061:APGTWA>2.0.CO;2
- Grinsted, A., Moore, J. C., and Jevrejeva, S. (2004). Application of the
  cross wavelet transform and wavelet coherence to geophysical time series.
  Nonlinear Processes in Geophysics, 11, 561-566.
  https://doi.org/10.5194/npg-11-561-2004

## License

MIT (see `LICENSE`). The licence of the MATLAB toolbox of A. Grinsted that
this code ports is in `THIRD_PARTY_NOTICES.md`.
The example data in `examples/data` are not covered by the MIT licence; they
are distributed under CC BY-NC 4.0 (see `examples/data/README.md`).
