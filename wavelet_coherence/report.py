"""Word report with the result tables (needs the python-docx package)."""

import datetime

import numpy as np

__all__ = ["write_word_report"]




def _valid_note(series):
    """Explanation of 'Valid samples' that matches how the global spectrum was averaged."""
    aware = {bool(r["settings"].get("coi_aware", True)) for r in series}
    if aware == {True}:
        where, mean = "outside the cone of influence", "all samples outside the cone of influence"
    elif aware == {False}:
        where, mean = "in the record", "all samples of the record (cone of influence not excluded)"
    else:
        where = "used for the global spectrum"
        mean = "the samples outside the cone of influence or all samples, as set for each series"
    return ("'Valid samples' = number of observed (not gap-filled) samples %s at the peak "
            "period. The global spectrum there is the mean over %s, including gap-filled ones "
            "(the Monte Carlo test fills its surrogates in the same way). " % (where, mean))

def _null_text(ps):
    how = {"data": "same length as the data", "grinsted": "length of Grinsted et al. (2004)"}
    return "%d AR(1) surrogate pairs (%s)" % (ps["mccount"], how.get(ps.get("null_length"), "length of Grinsted et al. (2004)"))

def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(v):
        return "-"
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 10 ** (-nd)):
        return f"{v:.{nd}e}"
    return f"{v:.{nd}f}"


def _borders(table):
    """Horizontal rules only: above and below the header, and at the bottom."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                      ("insideH", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val == "single":
            e.set(qn("w:sz"), "8")
            e.set(qn("w:color"), "000000")
        b.append(e)
    pr.append(b)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders")
        e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:color"), "000000")
        tb.append(e)
        tcPr.append(tb)


def _table(doc, caption, header, rows, note=None):
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    p = doc.add_paragraph()
    r = p.add_run(caption)
    r.bold = True
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.keep_with_next = True
    if not rows:
        doc.add_paragraph("No entries.")
        return
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            c.text = str(v)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in t.rows:
        for c in row.cells:
            for par in c.paragraphs:
                par.paragraph_format.space_after = Pt(0)
                for run in par.runs:
                    run.font.size = Pt(10)
    _borders(t)
    if note:
        q = doc.add_paragraph(note)
        q.runs[0].font.size = Pt(9)
        q.runs[0].italic = True


def write_word_report(path, series=(), names=(), pair=None, pair_names=None,
                      title="Wavelet analysis: result tables", source=None, time_unit=""):
    """Write the tables of analyze_series results (series, with names) and
    of an analyze_pair result (pair) to a .docx file. time_unit (e.g. "yr"
    or "days") is added to the headers of periods, times and durations."""
    u = f" ({time_unit})" if time_unit else ""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts")
    if rf is not None:
        rf.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia",
               "Times New Roman")
    h = doc.add_heading(title, level=1)
    for r in h.runs:
        r.font.name = "Times New Roman"
    info = f"Created {datetime.datetime.now():%Y-%m-%d %H:%M}"
    if source:
        info += f" from {source}"
    doc.add_paragraph(info)

    n = 0
    if not series and pair is not None:
        ps = pair["settings"]
        n += 1
        rows = [["Mother wavelet", ps["mother"].title() + (" (k0 = 6)" if ps["mother"].upper() == "MORLET" else "")],
                ["Time step", _fmt(ps["dt"], 6)],
                ["Scales per octave", _fmt(1 / ps["dj"], 0)],
                ["Smallest scale s0", _fmt(ps["s0"], 4)],
                ["Number of scales", str(ps["J1"] + 1)],
                ["Coherence significance", _null_text(ps)],
                ["Significance level", "95 %"],
                ["Random seed", str(ps["seed"])]]
        _table(doc, f"Table {n}. Settings", ["Item", "Value"], rows)
    if series:
        s0 = series[0]["settings"]
        n += 1
        rows = [["Mother wavelet", s0["mother"].title() + " (k0 = 6)" if s0["mother"].upper() == "MORLET"
                 else s0["mother"].title()],
                ["Time step", _fmt(s0["dt"], 6)],
                ["Scales per octave", _fmt(1 / s0["dj"], 0)],
                ["Smallest scale s0", _fmt(s0["s0"], 4)],
                ["Number of scales", str(s0["J1"] + 1)],
                ["Global-spectrum test", "Monte Carlo, %d AR(1) surrogates" % s0["nsim"]
                 if s0["gws_test"] == "montecarlo" else "analytic chi-square"],
                ["Significance level", f"{100 * s0['siglvl']:.0f} %"],
                ["Peak rule", f"local maxima >= {100 * s0['peak_frac']:.0f} % of the largest value"
                 + (f", period >= {s0['peak_pmin']:g}" if s0["peak_pmin"] is not None else "")],
                ["Random seed", ", ".join(f"{nm} {r['settings']['seed']}" for nm, r in zip(names, series))
                 if len({str(r["settings"]["seed"]) for r in series}) > 1 else str(s0["seed"])]]
        if pair is not None:
            rows.append(["Coherence significance", _null_text(pair["settings"])])
            rows.append(["Random seed (coherence)", str(pair["settings"]["seed"])])
        _table(doc, f"Table {n}. Settings", ["Item", "Value"], rows)

        n += 1
        rows = []
        for nm, r in zip(names, series):
            rep = r["input_report"]
            rows.append([nm, _fmt(rep.get("start")), _fmt(rep.get("end")), str(rep["n"]),
                         str(rep["n_missing"]), str(rep["n_gaps"]), str(rep["longest_gap"]),
                         _fmt(r["settings"]["ar1"], 3)])
        _table(doc, f"Table {n}. Input series", ["Series", "Start", "End", "Values",
                                                 "Missing (filled)", "Gaps", "Longest gap",
                                                 "Lag-1 autocorrelation"], rows,
               note="Each series is analyzed over its own span (first to last value). Missing "
                    "values inside the span were filled by linear interpolation before the "
                    "transform.")

        n += 1
        rows = []
        for nm, r in zip(names, series):
            for p in r["peaks"]:
                rows.append([nm, _fmt(p["period"]), _fmt(p["power"], 3), _fmt(p["level95"], 3),
                             _fmt(p["ratio"]), _fmt(p.get("p_scale"), 4),
                             str(p["n_valid"]) if p.get("n_valid") is not None else "-",
                             _fmt(p["significant"]), _fmt(p.get("significant_familywise"))])
        _table(doc, f"Table {n}. Peaks of the global wavelet spectrum",
               ["Series", "Period" + u, "Power", "95 % level", "Ratio", "p (scale)", "Valid samples",
                "Significant", "Family-wise"], rows,
               note="Ratio = power / 95 % level. " + _valid_note(series)
                    + "'Significant' is the test at the peak's own "
                    "scale; 'Family-wise' accounts for testing all scales at once.")

        n += 1
        rows = []
        for nm, r in zip(names, series):
            for iv in r["intervals"]:
                rows.append([nm, iv["band"], _fmt(iv["start"]), _fmt(iv["end"]), _fmt(iv["duration"])])
        _table(doc, f"Table {n}. Intervals of significant wavelet power outside the cone of influence",
               ["Series", "Period band" + u, "Start", "End", "Duration" + u], rows,
               note="Point-wise 95 % test at each time and period, not corrected for multiple testing: pure red noise also produces some intervals, so isolated short intervals should not be interpreted alone.")

    if pair is not None:
        a, b = pair_names or ("x", "y")
        n += 1
        rows = []
        for row in pair["phase_table"]:
            ok = row["n_significant"] > 0
            rows.append([row["band"], _fmt(row["mean_Rsq"]),
                         f"{100 * row['fraction_significant']:.0f}" if np.isfinite(row["fraction_significant"]) else "-",
                         _fmt(row["phase_mean_deg"], 1) if ok else "-",
                         _fmt(row["phase_sd_deg"], 1) if ok else "-",
                         _fmt(row["phase_R"]) if ok else "-"])
        rx = pair["input_report"]["x"]
        doc.add_paragraph(f"Cross-wavelet transform and coherence use the common period of both "
                          f"series, {_fmt(rx.get('start'))} to {_fmt(rx.get('end'))} "
                          f"({rx['n']} values).")
        _table(doc, f"Table {n}. Wavelet coherence and phase of {a} and {b} by period band",
               ["Period band" + u, "Mean R\u00b2", "Significant area (%)", "Mean phase (deg)",
                "Circular SD (deg)", "R"], rows,
               note=f"Phase is the angle of X conj(Y); positive = {a} leads {b}. Phase statistics "
                    "use only points where the coherence is significant (95 %) and outside the "
                    "cone of influence.")
        n += 1
        rows = [[iv["band"], _fmt(iv["start"]), _fmt(iv["end"]), _fmt(iv["duration"])]
                for iv in pair["intervals"]]
        _table(doc, f"Table {n}. Intervals of significant coherence outside the cone of influence",
               ["Period band" + u, "Start", "End", "Duration" + u], rows,
               note="Point-wise 95 % test at each time and period, not corrected for multiple testing: pure red noise also produces some intervals, so isolated short intervals should not be interpreted alone.")

    doc.save(path)
    return path
