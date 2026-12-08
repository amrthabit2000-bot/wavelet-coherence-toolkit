"""Example: toward and away monthly means of the geomagnetic aa index, 1868-2026.

The settings are those of Figure 1 of the source study ("Toward-Away
Differences of Geomagnetic Activity over 1868-2026"): monthly data,
12 scales per octave, smallest scale 0.5 yr, periods up to 64 yr,
Monte Carlo test of the global spectrum, peaks of at least 8 % of the
largest value and periods of at least 0.8 yr.

Run from the repository folder:  python examples/example_aa.py
Outputs (figures, CSV/JSON tables and, if python-docx is installed, a Word
file with the tables) are written to the folder examples/output.
Expected peaks: about 1, 11 and 46.8 yr; the 1-yr and 11-yr peaks stay
significant after the family-wise test in both series, the 46.8-yr peak
does not.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wavelet_coherence import analyze_series, analyze_pair, save_tables  # noqa: E402
from wavelet_coherence.plots import plot_series, plot_pair  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "output")
os.makedirs(out, exist_ok=True)

df = pd.read_csv(os.path.join(here, "data", "aa_toward_away_monthly_1868_2026.csv"))
d = pd.to_datetime(df["date"])
t = (d.dt.year + (d.dt.month - 1) / 12).to_numpy(float)   # decimal years
aaT = df["aaT"].to_numpy(float)
aaA = df["aaA"].to_numpy(float)

settings = dict(dj=1 / 12, s0=0.5, max_period=64)
rT = analyze_series(t, aaT, nsim=1000, peak_pmin=0.8, seed=1, **settings)
rA = analyze_series(t, aaA, nsim=1000, peak_pmin=0.8, seed=2, **settings)
# null_length="grinsted" reproduces the coherence test of the source study
# (MATLAB code of Grinsted et al. 2004); the package default is "data"
pair = analyze_pair(t, aaT, aaA, mccount=300, seed=12345, null_length="grinsted", **settings)

for name, r in (("aaT", rT), ("aaA", rA)):
    print(f"{name}: lag-1 autocorrelation {r['settings']['ar1']:.3f}")
    for p in r["peaks"]:
        print("  peak %6.2f yr  ratio %.2f  significant %-5s  family-wise %s"
              % (p["period"], p["ratio"], p["significant"], p["significant_familywise"]))
print("Coherence and phase (aaT relative to aaA):")
for row in pair["phase_table"]:
    print("  band %-8s  mean R2 %.2f  phase %7.1f +- %5.1f deg"
          % (row["band"], row["mean_Rsq"], row["phase_mean_deg"], row["phase_sd_deg"]))

save_tables(rT, os.path.join(out, "aaT"))
save_tables(rA, os.path.join(out, "aaA"))
save_tables(pair, os.path.join(out, "aaT_aaA"))
names = [r"$aa_{\mathrm{T}}$", r"$aa_{\mathrm{A}}$"]
plot_series([rT, rA], names=names, units=r"nT$^{2}$",
            fname=os.path.join(out, "Fig_wavelet_aaT_aaA.png"))
plot_pair(pair, names=tuple(names), fname=os.path.join(out, "Fig_coherence_aaT_aaA.png"))
try:
    from wavelet_coherence.report import write_word_report
    write_word_report(os.path.join(out, "tables_aaT_aaA.docx"), series=[rT, rA],
                      names=["aaT", "aaA"], pair=pair, pair_names=("aaT", "aaA"),
                      source="aa_toward_away_monthly_1868_2026.csv")
except ImportError:
    print("Word tables skipped (install python-docx)")
print("Files written to", out)
