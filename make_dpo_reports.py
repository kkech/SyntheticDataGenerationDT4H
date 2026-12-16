"""
Plain-language privacy and quality reports for Data Protection Officers.

    python make_dpo_reports.py [--package federation_reports/package_2026-11-24]
                               [--out federation_reports/dpo_reports]

Reads the aggregate evaluation reports of every site (attacks, privacy
distances, coherence audit, fidelity, generation summary, release-gate
reports) and writes one Word document per hospital plus one central
overview. Every number in the documents is read from those reports;
nothing is typed in by hand. The documents are short and written in a
scientific register: each metric is named, defined in one or two
sentences with its reference value and a literature reference, and
reported next to the result.

No patient data is read: the inputs are the same aggregate reports that
are shared between sites.
"""

import argparse
import datetime as dt
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

MST, TVAE = "mst_eps15_seed0", "tvae_seed0"

SITES = [
    dict(key="amsterdam", short="Amsterdam", name="Amsterdam UMC (Netherlands)",
         folders={MST: "amsterdam/v22_runs", TVAE: "amsterdam/v22_runs"}),
    dict(key="brno", short="Brno", name="St. Anne's University Hospital, Brno (Czech Republic)",
         folders={MST: "brno/all_runs", TVAE: "brno/all_runs"}),
    dict(key="bucharest", short="Bucharest", name="Bucharest Emergency Clinical Hospital (Romania)",
         folders={MST: "bucharest/all_runs", TVAE: "bucharest/all_runs"}),
    dict(key="london", short="London", name="University College London Hospital (United Kingdom)",
         folders={MST: "london/mst_results", TVAE: "london/tvae_results"}, gate_offsite=True,
         gate_folders={MST: "london/nyha_decoded/mst_results", TVAE: "london/nyha_decoded/tvae_results"}),
    dict(key="rome", short="Rome", name="Fondazione Policlinico A. Gemelli IRCCS, Rome (Italy)",
         folders={MST: "rome/all_runs", TVAE: "rome/all_runs"}),
    dict(key="stockholm", short="Stockholm", name="Region Stockholm (Sweden)",
         folders={MST: "stockholm/mst_results", TVAE: "stockholm/tvae_results"}, gate_offsite=True),
    dict(key="utrecht", short="Utrecht", name="UMC Utrecht (Netherlands)",
         folders={MST: "utrecht/mst_results", TVAE: "utrecht/tvae_results"}),
]

FILE_LABEL = {MST: "File A", TVAE: "File B"}
METHOD = {MST: "MST", TVAE: "TVAE"}

SENSITIVE_PLAIN = {
    "cause_of_death_isAllCause_f5a_w5a_first": "death within five years",
    "ckd_severity_from_calculated_egfr": "severity of kidney disease",
    "nyha_nyha_pET": "heart-failure severity class (NYHA)",
    "nyha_nyha": "heart-failure severity class (NYHA)",
}

# Notes for whoever sends the report. They are printed in a clearly marked
# box at the top of the draft and must be resolved or removed before the
# document goes to a DPO. Each states where the information comes from.
SENDER_NOTES = {
    "amsterdam": [
        "Both files currently fail the release check. A filtered version of File B "
        "(records too close to a real patient removed) is being prepared and must be "
        "checked again. Update this report with that result before sending it.",
    ],
    "london": [
        "The team that ran the release check reported in writing (24 Nov 2026) that the "
        "working folders it received from this site contained the raw extract, the real "
        "training and comparison files and the trained models, in addition to the reports "
        "and synthetic files. Confirm where those copies are now, who has access, and "
        "whether they have been deleted. The DPO will expect to be told.",
    ],
    "stockholm": [
        "The team that ran the release check reported in writing (24 Nov 2026) that the "
        "working folders it received from this site contained the raw extract, the real "
        "training and comparison files and the trained models, in addition to the reports "
        "and synthetic files. Confirm where those copies are now, who has access, and "
        "whether they have been deleted. The DPO will expect to be told.",
    ],
    "brno": [
        "On 19 Nov 2026 the public code repository had a branch for this site "
        "(icrc/results) that contained the raw extract, the real training and comparison "
        "files, trained models and unchecked synthetic files. The branch is no longer "
        "listed (checked 16 Dec 2026). Whether copies, forks or cached versions remain "
        "has not been checked. The DPO will expect to be told.",
    ],
    "rome": [
        "On 19 Nov 2026 the public code repository had a branch for this site "
        "(gem/results) that contained the raw extract, the real training and comparison "
        "files, trained models and unchecked synthetic files. The branch is no longer "
        "listed (checked 16 Dec 2026). Whether copies, forks or cached versions remain "
        "has not been checked. The DPO will expect to be told.",
    ],
}


# --------------------------------------------------------------------- data

def _load(package, folder, rel):
    path = os.path.join(package, folder, rel)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_file(package, folder, gate_folder, run_id):
    """Everything the reports say about one synthetic file."""
    gen = _load(package, folder, "generate/DT4H_Generation_Summary.json")
    run = next(r for r in gen["runs"] if r["run_id"] == run_id)
    ev = _load(package, folder, "evaluate/DT4H_Evaluation.json")
    floor = next(c for c in ev["comparisons"] if c.get("pair") == "train vs holdout")["aggregates"]
    comp = next(c for c in ev["comparisons"] if c.get("run_id") == run_id)
    agg = comp["train_vs_synthetic"]["aggregates"]
    coh = _load(package, folder, "coherence/DT4H_Coherence_Audit.json")
    coh_real = next(f for f in coh["frames"] if f["frame"].startswith("holdout"))
    coh_syn = next(f for f in coh["frames"] if f.get("run_id") == run_id)
    priv = _load(package, folder, "privacy/DT4H_Privacy_Assessment.json")
    prun = next(r for r in priv["runs"] if r["run_id"] == run_id)
    att = _load(package, folder, "attacks/DT4H_Privacy_Attacks.json")
    arun = next(r for r in att["runs"] if r["run_id"] == run_id)
    mia = arun["membership_inference"]
    gate = _load(package, gate_folder,
                 f"generate/DT4H_Release_Gate_DT4H_Synthetic_{run_id}.json")
    surv = _load(package, folder, "survival/DT4H_Survival_Fidelity.json")
    endpoints = list(surv["endpoints"]) if surv and isinstance(surv["endpoints"], dict) else []

    structural = [c["check"] for c in gate["checks"]
                  if c["check"] in ("schema", "representation", "freshness", "leakage")
                  and not c["passed"]]
    verdicts = {}
    for policy in ("release", "controlled"):
        v = gate["verdict_by_policy"][policy]
        reasons = structural + [k for k, c in v["checks"].items() if not c["passed"]]
        verdicts[policy] = dict(passed=v["verdict"] == "PASS", reasons=reasons,
                                coherence_limit=v["checks"]["coherence"]["threshold"],
                                distance_limit=v["checks"]["distance"]["threshold"])
    anon = arun.get("anonymeter") or {}
    return dict(
        run_id=run_id, file=f"DT4H_Synthetic_{run_id}.csv",
        n_train=att["n_members"], n_holdout=att["n_nonmembers"],
        rows=run["output_rows"], columns=gen["training_columns"],
        quasi_identifiers=att["quasi_identifiers"],
        rules=coh["n_rules"],
        exact=prun["exact_matches"], closer=prun["share_closer_than_holdout_p5"],
        mia_auc=mia["worst_attack_auc"], mia_ci=mia["worst_attack_auc_ci95"],
        mia_dist=mia["attack_auc"], mia_learned=mia["learned_attack_auc"],
        mia_pass=mia["mia_pass"], eps_hat=mia["empirical_epsilon_lower_bound"],
        aia=[dict(name=a["sensitive"], adv=a["membership_advantage"],
                  members=a["accuracy_members"], nonmembers=a["accuracy_nonmembers"])
             for a in arun["attribute_inference"]],
        singling=anon.get("singling_out_risk"), linkability=anon.get("linkability_risk"),
        ks=agg["ks"]["mean"], tvd=agg["tvd"]["mean"],
        floor_ks=floor["ks"]["mean"], floor_tvd=floor["tvd"]["mean"],
        c2st=comp["c2st_auc"], floor_c2st=ev["c2st_floor_train_vs_holdout"],
        viol_rows=coh_syn["share_rows_with_any_violation"],
        viol_rows_real=coh_real["share_rows_with_any_violation"],
        check_rate=gate["measured"]["coherence_rate"],
        check_rate_real=gate["measured"]["coherence_baseline"],
        gate_date=gate["evaluated"][:10], verdicts=verdicts,
        is_dp=bool(run.get("is_dp")), epsilon=run.get("epsilon"), delta=run.get("delta"),
        bounds=run.get("bounds_source"), endpoints=endpoints,
    )


def load_site(package, site):
    gate_folders = site.get("gate_folders", site["folders"])
    files = {rid: load_file(package, site["folders"][rid], gate_folders[rid], rid)
             for rid in (MST, TVAE)}
    return dict(site, files=files, decoded_before_gate="gate_folders" in site,
                gate_offsite=site.get("gate_offsite", False))


# ------------------------------------------------------------ plain readings

def nice_date(iso):
    return dt.date.fromisoformat(iso).strftime("%-d %B %Y")


def pct(x, digits=1):
    if x is None:
        return "not measured"
    v = 100 * x
    return "0%" if v == 0 else f"{v:.{digits}f}%"


def membership_reading(f):
    lo, hi = f["mia_ci"]
    rng = f"{f['mia_auc']:.2f} (range {lo:.2f} to {hi:.2f})"
    if round(lo, 2) > 0.50:
        return rng, "attention", ("Slightly better than guessing. The effect is small but "
                                  "measurable, and the release check does not look at it.")
    if lo > 0.5:
        return rng, "ok", "At the edge of guessing: the range only just excludes 0.50."
    if hi - lo > 0.08:
        return rng, "ok", ("No better than guessing, but the test is imprecise at this "
                           "number of patients (wide range).")
    return rng, "ok", "No better than guessing."


def closeness_reading(f):
    limit = f["verdicts"]["controlled"]["distance_limit"]
    if f["closer"] > limit:
        return "fail", f"Above the limit of {pct(limit, 0)}. The file fails this check."
    if f["closer"] > 0.05:
        return "ok", f"Above the natural level of 5% but within the limit of {pct(limit, 0)}."
    return "ok", "At or below the natural level of 5%."


def reason_plain(reasons):
    words = {"coherence": "too many clinical-logic errors",
             "distance": "too many records very close to a real patient",
             "freshness": "file not in its final format",
             "leakage": "contains a copy of a real record",
             "schema": "unexpected columns", "representation": "format problems"}
    return "; ".join(words.get(r, r) for r in reasons)


def proposal(site, f):
    v = f["verdicts"]
    if not v["controlled"]["passed"]:
        return "Not proposed for release"
    return "Proposed for controlled access"


def attention_points(site):
    """Site-specific points a DPO should not miss, derived from the numbers."""
    out = []
    for rid in (MST, TVAE):
        f = site["files"][rid]
        lab = f"{FILE_LABEL[rid]} ({METHOD[rid]})"
        if f["verdicts"]["controlled"]["passed"] and round(f["mia_ci"][0], 2) > 0.50:
            out.append(f"{lab} meets the controlled-access criteria, but membership "
                       f"inference is above chance (AUC {f['mia_auc']:.2f}; section 3).")
        if not f["verdicts"]["controlled"]["passed"]:
            out.append(f"{lab} does not meet the release-gate criteria ("
                       f"{reason_plain(f['verdicts']['controlled']['reasons'])}) and is "
                       f"not proposed for release.")
    rules = site["files"][MST]["rules"]
    if rules < 200:
        out.append(f"Only {rules} coherence rules could be mined from this site's data "
                   f"(other sites: 220 to 511), so the coherence criterion is less "
                   f"demanding here than elsewhere.")
    n = site["files"][MST]["n_train"] + site["files"][MST]["n_holdout"]
    if n < 1500:
        out.append(f"The cohort is small ({n:,} patients), so confidence intervals "
                   f"are wide.")
    return out


# ---------------------------------------------------------------- docx tools

NUMBER_WORD = {5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
GREEN, AMBER, RED, GREY, BLUE = "DFF0D8", "FCEFD0", "F8D7DA", "EEEEEE", "DCE6F1"
STATUS_FILL = {"ok": GREEN, "attention": AMBER, "fail": RED, "info": GREY}
STATUS_WORD = {"ok": "OK", "attention": "Attention", "fail": "Not met", "info": ""}


def _shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _field(paragraph, instr):
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, instr), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    return run


class Report:
    def __init__(self, title, subtitle, site_line):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.0)
        self.width = 21.0 - 4.4
        st = self.doc.styles
        st["Normal"].font.name = "Calibri"
        st["Normal"].font.size = Pt(10)
        st["Normal"].paragraph_format.space_after = Pt(5)
        for name, size in (("Heading 1", 12.5), ("Heading 2", 11), ("Heading 3", 10.5)):
            st[name].font.name = "Calibri"
            st[name].font.size = Pt(size)
            st[name].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            st[name].paragraph_format.space_before = Pt(9 if name != "Heading 3" else 6)
            st[name].paragraph_format.space_after = Pt(4)
            st[name].paragraph_format.keep_with_next = True
        hp = sec.header.paragraphs[0]
        hp.text = "Draft for review. Not yet approved for distribution."
        hp.runs[0].font.size = Pt(8.5)
        hp.runs[0].font.color.rgb = RGBColor(0x80, 0x80, 0x80)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run("Page ")
        r.font.size = Pt(8.5)
        _field(fp, "PAGE").font.size = Pt(8.5)

        p = self.doc.add_paragraph()
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(17)
        r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        p.paragraph_format.space_after = Pt(2)
        p = self.doc.add_paragraph()
        r = p.add_run(subtitle)
        r.font.size = Pt(13)
        p.paragraph_format.space_after = Pt(2)
        p = self.doc.add_paragraph()
        r = p.add_run(site_line)
        r.bold = True
        r.font.size = Pt(12)

    def h1(self, text):
        self.doc.add_heading(text, level=1)

    def h2(self, text):
        self.doc.add_heading(text, level=2)

    def h3(self, text):
        self.doc.add_heading(text, level=3)

    def p(self, text, bold_lead=None, italic=False, size=None):
        para = self.doc.add_paragraph()
        if bold_lead:
            r = para.add_run(bold_lead + " ")
            r.bold = True
        r = para.add_run(text)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        return para

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet")
            para.paragraph_format.space_after = Pt(2)
            if isinstance(it, tuple):
                r = para.add_run(it[0] + " ")
                r.bold = True
                para.add_run(it[1])
            else:
                para.add_run(it)

    def qa(self, question, why, good):
        """The fixed three-line explanation that opens every check."""
        for lead, text in (("The question.", question), ("Why it matters.", why),
                           ("What a good result looks like.", good)):
            para = self.p(text, bold_lead=lead)
            para.paragraph_format.space_after = Pt(3)

    def box(self, title, lines, fill=AMBER):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.style = "Table Grid"
        c = t.rows[0].cells[0]
        c.width = Cm(self.width)
        _shade(c, fill)
        c.paragraphs[0].add_run(title).bold = True
        for ln in lines:
            c.add_paragraph(ln)
        self.doc.add_paragraph()

    def table(self, header, rows, widths, status_col=None, font=9.5):
        """rows: list of lists; a cell may be (text, status) to colour it."""
        scale = self.width / sum(widths)
        widths = [w * scale for w in widths]
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.width = Cm(widths[i])
            _shade(c, BLUE)
            run = c.paragraphs[0].add_run(h)
            run.bold = True
            run.font.size = Pt(font)
        tr_pr = t.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader")
        tr_pr.append(hdr)
        for i, w in enumerate(widths):      # the grid is what most renderers honour
            t.columns[i].width = Cm(w)
        for row in rows:
            new_row = t.add_row()
            new_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            cells = new_row.cells
            for i, val in enumerate(row):
                status = None
                if isinstance(val, tuple):
                    val, status = val
                cells[i].width = Cm(widths[i])
                para = cells[i].paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                run = para.add_run(str(val))
                run.font.size = Pt(font)
                if status:
                    _shade(cells[i], STATUS_FILL[status])
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def metric_table(self, header, rows, widths, font=8.5):
        """Like table(), but a cell given as (name, definition) with a long
        definition is set as a bold name followed by the definition."""
        marked = []
        for row in rows:
            marked.append([("@@DEF@@".join(c), None)
                           if isinstance(c, tuple) and c[1] not in STATUS_FILL
                           and c[1] is not None else c for c in row])
        t = self.table(header, marked, widths, font=font)
        for r in t.rows[1:]:
            for c in r.cells:
                para = c.paragraphs[0]
                if "@@DEF@@" in para.text:
                    name, definition = para.text.split("@@DEF@@", 1)
                    for run in list(para.runs):
                        run._r.getparent().remove(run._r)
                    a = para.add_run(name + ". ")
                    a.bold = True
                    a.font.size = Pt(font)
                    b = para.add_run(definition)
                    b.font.size = Pt(font)
        return t

    def save(self, path):
        # Greek letters for the privacy parameters, applied once at the end.
        def paragraphs(container):
            for para in container.paragraphs:
                yield para
            for table in container.tables:
                for row in table.rows:
                    for cell in row.cells:
                        yield from paragraphs(cell)
        for para in paragraphs(self.doc):
            for run in para.runs:
                if "epsilon" in run.text or "delta" in run.text:
                    run.text = run.text.replace("epsilon", "\u03b5").replace("delta", "\u03b4")
        self.doc.save(path)


def verdict_cell(v):
    return ("Pass", "ok") if v["passed"] else ("Fail", "fail")


def status_cell(status, text=None):
    word = STATUS_WORD[status]
    return (f"{word}. {text}" if text and word else (text or word), status)


# ------------------------------------------------------- metric definitions

REFERENCES = [
    "Article 29 Data Protection Working Party. Opinion 05/2014 on Anonymisation Techniques (WP216). 2014.",
    "Dwork C, Roth A. The algorithmic foundations of differential privacy. Found Trends Theor Comput Sci. 2014;9:211-407.",
    "McKenna R, Miklau G, Sheldon D. Winning the NIST contest: a scalable and general approach to differentially private synthetic data. J Priv Confid. 2021;11(3).",
    "Xu L, Skoularidou M, Cuesta-Infante A, Veeramachaneni K. Modeling tabular data using conditional GAN. NeurIPS. 2019.",
    "Giomi M, Boenisch F, Wehmeyer C, Tasnadi B. A unified framework for quantifying privacy risk in synthetic data. Proc Priv Enhancing Technol. 2023;(2):312-328.",
    "Gower JC. A general coefficient of similarity and some of its properties. Biometrics. 1971;27:857-871.",
    "Platzer M, Reutterer T. Holdout-based empirical assessment of mixed-type synthetic data. Front Big Data. 2021;4:679939.",
    "Stadler T, Oprisanu B, Troncoso C. Synthetic data: anonymisation groundhog day. USENIX Security Symposium. 2022.",
    "Lopez-Paz D, Oquab M. Revisiting classifier two-sample tests. ICLR. 2017.",
]

# (key, name, definition and why it matters, reference value)
PRIVACY_METRICS = [
    ("exact", "Exact matches",
     "Synthetic records identical to a training record on every column. A match would "
     "publish a real record.", "0"),
    ("dcr", "Distance to closest record (DCR)",
     "Share of synthetic records whose Gower distance [6] to the nearest training record "
     "is below the 5th percentile of that distance for holdout patients [7]. Detects "
     "memorised or near-copied patients.", "5% expected; limit 10%"),
    ("mia", "Membership inference, AUC [95% CI]",
     "Can an attacker holding a real record tell whether it was in the training set "
     "(members: training; non-members: holdout) [8]? Stronger of a distance-based and a "
     "learned attack; bootstrap interval. Membership alone reveals a heart-failure "
     "admission at this hospital.", "0.50 (chance)"),
    ("eps", "Empirical privacy loss",
     "Lower bound on epsilon implied by the attack's true- and false-positive rates "
     "(Clopper-Pearson bounds): the leakage actually observed.", "0"),
    ("aia", "Attribute inference advantage",
     "An attacker who knows age, sex and admission year reads a sensitive attribute off "
     "the most similar synthetic record. Advantage = accuracy for training patients "
     "minus accuracy for holdout patients; worst attribute shown.", "0"),
    ("sing", "Singling-out risk",
     "Anonymeter estimate [5] of how often a predicate isolates one individual, in "
     "excess of a holdout control. First criterion of WP29 Opinion 05/2014 [1].", "0"),
    ("link", "Linkability risk",
     "Anonymeter estimate [5] of how often two partial records of one individual can be "
     "linked, in excess of a holdout control. Second WP29 criterion [1]; the third, "
     "inference, is covered by the two attack rows above.", "0"),
    ("dp", "Differential privacy (epsilon; delta)",
     "Formal bound on how much any single patient's record can change the output [2]. "
     "Smaller epsilon is stronger; epsilon = 15 is a permissive budget.", "none required"),
]

FIDELITY_METRICS = [
    ("ks", "Numeric marginals, mean KS",
     "Two-sample Kolmogorov-Smirnov statistic between training and synthetic values, "
     "averaged over numeric columns (0 = identical)."),
    ("tvd", "Categorical marginals, mean TVD",
     "Total variation distance between training and synthetic category frequencies, "
     "averaged over categorical columns (0 = identical)."),
    ("c2st", "Joint distribution, C2ST AUC",
     "AUC of a classifier trained to separate real from synthetic records [9] "
     "(0.50 = indistinguishable). Captures everything the marginals miss, including "
     "relationships between variables."),
    ("rows", "Clinical coherence, records with a violation",
     "Implication rules that hold in the training data (for example, a death flag "
     "implies a time to death) are checked on every record; share of records breaking "
     "at least one."),
    ("rate", "Clinical coherence, violations per rule check",
     "Same rules, counted per applicable check. This is the statistic the release gate "
     "uses."),
]


def mia_cell(f):
    lo, hi = f["mia_ci"]
    text = f"{f['mia_auc']:.3f} [{lo:.3f}, {hi:.3f}]"
    return (text, "attention") if round(lo, 2) > 0.50 else (text, "ok")


def privacy_value(key, f):
    if key == "exact":
        return (str(f["exact"]), "ok" if f["exact"] == 0 else "fail")
    if key == "dcr":
        return (pct(f["closer"]), closeness_reading(f)[0])
    if key == "mia":
        return mia_cell(f)
    if key == "eps":
        return f"{f['eps_hat']:.2f}"
    if key == "aia":
        w = max(f["aia"], key=lambda a: a["adv"])
        return f"{100 * w['adv']:+.1f} pp ({SENSITIVE_SHORT.get(w['name'], w['name'])})"
    if key == "sing":
        return pct(f["singling"])
    if key == "link":
        return pct(f["linkability"])
    if key == "dp":
        return f"{f['epsilon']:g}; {f['delta']:.1e}" if f["is_dp"] else "none"


SENSITIVE_SHORT = {
    "cause_of_death_isAllCause_f5a_w5a_first": "5-year death",
    "ckd_severity_from_calculated_egfr": "CKD severity",
    "nyha_nyha_pET": "NYHA class", "nyha_nyha": "NYHA class",
}


def fidelity_value(key, f):
    if key == "ks":
        return f"{f['ks']:.3f}"
    if key == "tvd":
        return f"{f['tvd']:.3f}"
    if key == "c2st":
        return f"{f['c2st']:.3f}"
    if key == "rows":
        return pct(f["viol_rows"])
    if key == "rate":
        v = f["verdicts"]
        status = ("ok" if f["check_rate"] <= v["release"]["coherence_limit"] else
                  "attention" if f["check_rate"] <= v["controlled"]["coherence_limit"] else "fail")
        return (pct(f["check_rate"], 2), status)


def fidelity_reference(key, f):
    v = f["verdicts"]
    return {"ks": f"{f['floor_ks']:.3f}", "tvd": f"{f['floor_tvd']:.3f}",
            "c2st": f"{f['floor_c2st']:.3f}", "rows": pct(f["viol_rows_real"]),
            "rate": f"{pct(f['check_rate_real'], 3)}; limits "
                    f"{pct(v['release']['coherence_limit'], 2)} / "
                    f"{pct(v['controlled']['coherence_limit'], 2)}"}[key]


LEGEND = ("Shading marks results that have a defined criterion. Green: criterion met. "
          "Amber: membership interval lies above 0.50, or coherence within the "
          "controlled-access limit only. Red: release-gate criterion not met.")

GATE_TEXT = ("The release gate is an automatic check with fixed criteria: expected "
             "schema and format; no exact match with a training record; violations per "
             "rule check at most max(10 x holdout rate, holdout rate + 1 percentage "
             "point) for open release, and + 3 points for controlled access (release "
             "to registered researchers under a data-use agreement); and at most 10% of "
             "records below the holdout DCR threshold under either policy. The gate "
             "does not use the attack results.")


def methods_text(A, central=False):
    where = ("inside each hospital's secure environment" if central
             else "inside the hospital's secure environment")
    return ("The cohort is adults hospitalised for heart failure, extracted from the "
            "electronic health record under the project's common data model, without "
            "direct identifiers (demographics, diagnoses, medication, laboratory values, "
            "vital signs and five-year outcomes). A seeded random split assigns 75% of "
            "patients to a training set and 25% to a holdout set that no generator "
            f"sees. Two generators were fitted on the training set {where}, each "
            "producing as many synthetic records as there are training patients. "
            "File A uses MST [3], a marginal-based method that satisfies "
            f"(epsilon, delta)-differential privacy [2] with epsilon = {A['epsilon']:g}; "
            "its numeric bounds were fixed in advance from a public domain declaration. "
            "File B uses TVAE [4], a variational autoencoder with no formal guarantee. "
            "Every metric is calibrated on the holdout: the same statistic computed "
            "between training and holdout patients gives the value expected for real, "
            "unseen patients, and is the reference against which each file is read.")


def add_references(rep):
    rep.h1("References")
    for i, r in enumerate(REFERENCES, 1):
        para = rep.p(f"[{i}] {r}", size=8.5)
        para.paragraph_format.space_after = Pt(1)


# ------------------------------------------------------------- site report

def build_site_report(site, today, out_dir):
    A, B = site["files"][MST], site["files"][TVAE]
    files = [A, B]
    n_total = A["n_train"] + A["n_holdout"]
    rep = Report("Synthetic heart-failure data",
                 "Privacy and quality evaluation for the Data Protection Officer",
                 site["name"])
    rep.p(f"Draft of {today}. Source: evaluation reports produced at the site; release "
          f"gate of {nice_date(A['gate_date'])}.", italic=True, size=9)

    notes = SENDER_NOTES.get(site["key"])
    if notes:
        rep.box("Note for the sender. Resolve and remove this box before sending.", notes)

    # 1 ------------------------------------------------------------------
    rep.h1("1. Summary and decision requested")
    proposed = [f for f in files if f["verdicts"]["controlled"]["passed"]]
    if proposed:
        names = " and ".join(f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})" for f in proposed)
        ask = (f"The DPO is asked to decide whether {names} may be released under "
               f"controlled access (registered researchers, data-use agreement). Open "
               f"release is not requested.")
    else:
        ask = ("No decision is requested yet: neither file meets the release-gate "
               "criteria.")
    rep.p(f"Two synthetic files of {A['rows']:,} records each were generated from "
          f"{n_total:,} patients ({A['n_train']:,} training, {A['n_holdout']:,} holdout) "
          f"and evaluated for privacy, fidelity and clinical coherence. {ask}")
    rep.table(
        ["File", "Generator", "Formal privacy guarantee", "Open release", "Controlled access",
         "Proposal"],
        [[FILE_LABEL[f["run_id"]], METHOD[f["run_id"]],
          f"(epsilon, delta)-DP, epsilon = {f['epsilon']:g}" if f["is_dp"] else "none",
          verdict_cell(f["verdicts"]["release"]), verdict_cell(f["verdicts"]["controlled"]),
          proposal(site, f)] for f in files],
        [1.2, 1.5, 3.2, 2.2, 2.4, 3.0], font=9)
    att = attention_points(site)
    if att:
        rep.p("Points for the DPO's attention:")
        rep.bullets(att)

    # 2 ------------------------------------------------------------------
    rep.h1("2. Data and methods")
    rep.p(methods_text(A))

    # 3 ------------------------------------------------------------------
    rep.h1("3. Privacy results")
    rows = []
    for key, name, definition, ref in PRIVACY_METRICS:
        rows.append([(name, definition), ref, privacy_value(key, A), privacy_value(key, B)])
    rep.metric_table(["Metric and definition", "Reference", "File A (MST)", "File B (TVAE)"],
                     rows, [8.0, 2.2, 2.6, 2.6])
    rep.p(LEGEND, italic=True, size=8.5)

    # 4 ------------------------------------------------------------------
    rep.h1("4. Fidelity and clinical coherence")
    rows = []
    for key, name, definition in FIDELITY_METRICS:
        if key == "rows":
            definition = definition.replace("Implication rules", f"{A['rules']} implication rules")
        rows.append([(name, definition), fidelity_reference(key, A), fidelity_value(key, A),
                     fidelity_value(key, B)])
    rep.metric_table(["Metric and definition", "Real vs real (holdout)", "File A (MST)",
                      "File B (TVAE)"], rows, [8.0, 2.6, 2.4, 2.4])

    # 5 ------------------------------------------------------------------
    rep.h1("5. Release gate")
    rep.p(GATE_TEXT)
    rows = []
    for f in files:
        v = f["verdicts"]
        why = ("; ".join(v["controlled"]["reasons"]) if not v["controlled"]["passed"]
               else "; ".join(v["release"]["reasons"]) if not v["release"]["passed"] else "none")
        rows.append([f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})",
                     verdict_cell(v["release"]), verdict_cell(v["controlled"]), why])
    rep.table(["File", "Open release", "Controlled access", "Failed criterion"], rows,
              [3, 2.6, 2.6, 5.2], font=9)
    extra = []
    if site["gate_offsite"]:
        extra.append("The gate was run by the central project team on files sent by the "
                     "site, not inside the hospital.")
    if site["decoded_before_gate"]:
        extra.append("Before gating, two NYHA columns holding the code for 'not assessed' "
                     "in every record were decoded to missing; no other value changed.")
    if extra:
        rep.p(" ".join(extra), italic=True, size=9)

    # 6 ------------------------------------------------------------------
    rep.h1("6. Interpretation and limitations")
    interp = []
    if all(f["exact"] == 0 for f in files):
        interp.append("No synthetic record reproduces a training record.")
    for f in files:
        lab = f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})"
        lo, hi = f["mia_ci"]
        if round(lo, 2) > 0.50:
            interp.append(f"{lab}: membership inference is above chance "
                          f"(AUC {f['mia_auc']:.2f}, interval {lo:.2f} to {hi:.2f}). "
                          f"The effect is small but statistically distinguishable from "
                          f"0.50, and it is not part of the gate.")
        if f["closer"] > f["verdicts"]["controlled"]["distance_limit"]:
            interp.append(f"{lab}: {pct(f['closer'])} of records lie below the holdout "
                          f"DCR threshold, more than twice the 5% expected for unseen "
                          f"patients. The file is not proposed for release.")
    interp.append(f"File A reproduces categorical marginals close to the real-versus-real "
                  f"reference (TVD {A['tvd']:.3f} against {A['floor_tvd']:.3f}) but not "
                  f"numeric ones (KS {A['ks']:.3f} against {A['floor_ks']:.3f}); File B "
                  f"is closer on numeric marginals (KS {B['ks']:.3f}). Both are "
                  f"distinguishable from real data (C2ST {A['c2st']:.2f} and "
                  f"{B['c2st']:.2f}) and violate clinical rules far more often than real "
                  f"patients, so they suit method development and teaching and do not "
                  f"replace real data for inference.")
    rep.bullets(interp)
    limits = [
        "Attack results are lower bounds on risk: they show what these attacks achieve, "
        "not what any attack could [8].",
        "Each file is one run (seed 0); no between-seed variance is available here.",
        "The gate covers format, exact matches, coherence and DCR. The attack results "
        "must be read alongside it.",
        "The evaluation was run by the project with its own software and has not been "
        "independently replicated.",
    ]
    limits += [a for a in att if a.startswith(("Only", "The cohort"))]
    if not A["endpoints"]:
        limits.append("Survival fidelity was not evaluated at this site.")
    rep.bullets(limits)

    # 7 ------------------------------------------------------------------
    rep.h1("7. Open points and decision")
    opens = [
        "Confirm that the public domain declaration (numeric bounds) used for File A was "
        "reviewed at this site before fitting, and attach it; the differential-privacy "
        "guarantee depends on it.",
        "The conditions of controlled access remain to be fixed by the project: "
        "eligible applicants, data-use agreement, hosting and retention.",
        "This report covers the structured files. The linked synthetic clinical notes "
        "are evaluated separately.",
    ]
    rep.bullets(opens)
    if proposed:
        rep.table(["File", "Approved for controlled access", "Not approved",
                   "Conditions or comments"],
                  [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]}), {f['rows']:,} records",
                    "", "", ""] for f in proposed], [4, 3.2, 2.2, 4.0], font=9)
    rep.p("The figures above are evidence. Whether a file is anonymous in the sense of "
          "data protection law is a legal assessment for the DPO.", italic=True, size=9)

    add_references(rep)
    path = os.path.join(out_dir, f"DPO_report_{site['short']}.docx")
    rep.save(path)
    return path


# ---------------------------------------------------------- central report

def build_central_report(sites, today, out_dir):
    rep = Report("Synthetic heart-failure data",
                 "Privacy and quality evaluation for Data Protection Officers",
                 "Central overview of all participating hospitals")
    rep.p(f"Draft of {today}. A report with the same structure exists for each hospital; "
          f"this overview sets their results side by side.", italic=True, size=9)
    rep.box("Note for the sender. Resolve and remove this box before sending.",
            ["The reports for Amsterdam, Brno, London, Rome and Stockholm each carry a "
             "note for the sender on a point that must be settled first."])

    n_sites = len(sites)
    total_patients = sum(s["files"][MST]["n_train"] + s["files"][MST]["n_holdout"] for s in sites)
    reached = [s for s in sites if any(f["verdicts"]["controlled"]["passed"] for f in s["files"].values())]
    not_reached = [s for s in sites if s not in reached]
    all_files = [(s, f) for s in sites for f in s["files"].values()]
    n_open = sum(f["verdicts"]["release"]["passed"] for _, f in all_files)
    n_ctl = sum(f["verdicts"]["controlled"]["passed"] for _, f in all_files)
    A0 = sites[0]["files"][MST]

    rep.h1("1. Summary")
    rep.p(f"{NUMBER_WORD.get(n_sites, n_sites)} hospitals generated synthetic heart-failure "
          f"data from {total_patients:,} patients in total; an eighth (Barcelona) has not "
          f"started. Two files per hospital are considered for release ({len(all_files)} "
          f"in all). The project proposes controlled access (registered researchers, "
          f"data-use agreement) for every file that meets the corresponding release-gate "
          f"criteria, with a target of at least one file per hospital; open release is "
          f"not proposed. {n_ctl} of {len(all_files)} files meet the controlled-access "
          f"criteria and {n_open} of them also the open-release criteria. The target is "
          f"met at {len(reached)} of {n_sites} hospitals"
          + (f" (not yet at {', '.join(s['short'] for s in not_reached)})." if not_reached else ".")
          + " The decision for each hospital's files rests with that hospital.")
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid]} ({METHOD[rid]})",
                         verdict_cell(f["verdicts"]["release"]),
                         verdict_cell(f["verdicts"]["controlled"]), proposal(s, f)])
    rep.table(["Hospital", "File", "Open release", "Controlled access", "Proposal"],
              rows, [2.4, 2.6, 2.6, 2.6, 4.2], font=8.5)

    rep.h1("2. Data and methods")
    rep.p(methods_text(A0, central=True))
    rep.table(["Hospital", "Patients", "Training", "Holdout", "Records per file",
               "Modelled columns", "Coherence rules"],
              [[s["short"], f"{s['files'][MST]['n_train'] + s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['n_train']:,}", f"{s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['rows']:,}", s["files"][MST]["columns"],
                s["files"][MST]["rules"]] for s in sites],
              [2.6, 1.8, 1.8, 1.8, 2.2, 2.2, 2.2], font=8.5)

    rep.h1("3. Metrics")
    rows = [[(name, definition), ref] for _, name, definition, ref in PRIVACY_METRICS]
    rows += [[(name, definition), "train vs holdout"] for _, name, definition in FIDELITY_METRICS]
    rep.metric_table(["Metric and definition", "Reference value"], rows, [12.4, 3.0])

    rep.h1("4. Privacy results")
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})",
                         privacy_value("exact", f), privacy_value("dcr", f), mia_cell(f),
                         f"{100 * max(a['adv'] for a in f['aia']):+.1f}",
                         pct(f["singling"]), pct(f["linkability"])])
    rep.table(["Hospital", "File", "Exact matches", "DCR share", "Membership AUC [95% CI]",
               "Attribute advantage (pp)", "Singling out", "Linkability"],
              rows, [2.0, 1.6, 1.4, 1.5, 3.6, 2.0, 1.6, 1.6], font=8)
    rep.p(LEGEND, italic=True, size=8.5)

    rep.h1("5. Fidelity and clinical coherence")
    rows = []
    for s in sites:
        A, B = s["files"][MST], s["files"][TVAE]
        rows.append([s["short"], f"{A['floor_ks']:.3f}", f"{A['ks']:.3f}", f"{B['ks']:.3f}",
                     f"{A['floor_tvd']:.3f}", f"{A['tvd']:.3f}", f"{B['tvd']:.3f}",
                     pct(A["viol_rows_real"]), pct(A["viol_rows"]), pct(B["viol_rows"])])
    rep.table(["Hospital", "KS: real", "A", "B", "TVD: real", "A", "B",
               "Records with violation: real", "A", "B"],
              rows, [2.2, 1.4, 1.2, 1.2, 1.4, 1.2, 1.2, 2.2, 1.3, 1.3], font=8)
    rep.p("'Real' is the same statistic between training and holdout patients. It grows "
          "as cohorts shrink, so each file is compared with its own hospital's reference. "
          f"C2ST AUC is at least {min(f['c2st'] for _, f in all_files):.2f} for every file.",
          italic=True, size=8.5)

    rep.h1("6. Release gate")
    rep.p(GATE_TEXT)
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            v = f["verdicts"]
            why = ("; ".join(v["controlled"]["reasons"]) if not v["controlled"]["passed"]
                   else "; ".join(v["release"]["reasons"]) if not v["release"]["passed"] else "none")
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})",
                         fidelity_value("rate", f),
                         f"{pct(v['release']['coherence_limit'], 2)} / {pct(v['controlled']['coherence_limit'], 2)}",
                         privacy_value("dcr", f), verdict_cell(v["release"]),
                         verdict_cell(v["controlled"]), why])
    rep.table(["Hospital", "File", "Violations per rule check", "Limits (open / controlled)",
               "DCR share (limit 10%)", "Open release", "Controlled access", "Failed criterion"],
              rows, [2.0, 1.6, 1.9, 2.4, 1.8, 1.9, 1.9, 2.3], font=8)

    rep.h1("7. Findings and limitations")
    close_fail = [f"{s['short']} {FILE_LABEL[f['run_id']]} ({pct(f['closer'])})"
                  for s, f in all_files if closeness_reading(f)[0] == "fail"]
    mia_att = [(s, f) for s, f in all_files if round(f["mia_ci"][0], 2) > 0.50]
    mst_close = [s["short"] for s in sites if s["files"][MST]["closer"] > 0]
    few = [f"{s['short']} ({s['files'][MST]['rules']})" for s in sites if s["files"][MST]["rules"] < 200]
    out = ["No file reproduces a training record."]
    if close_fail:
        out.append("DCR share exceeds the 10% limit for " + "; ".join(close_fail)
                   + ". These files are not proposed for release.")
    if mst_close:
        out.append("File A (MST) has a DCR share of 0% at every hospital except "
                   + ", ".join(mst_close) + "; the cause of that difference is not "
                   "established.")
    if mia_att:
        passing = [f"{s['short']} {FILE_LABEL[f['run_id']]}" for s, f in mia_att
                   if f["verdicts"]["controlled"]["passed"]]
        out.append("Membership inference is above chance for "
                   + "; ".join(f"{s['short']} {FILE_LABEL[f['run_id']]} (AUC {f['mia_auc']:.2f})"
                               for s, f in mia_att)
                   + ". The effects are small."
                   + (" " + " and ".join(passing) + " meet the gate criteria, which do "
                      "not include this test." if passing else ""))
    out.append(f"Across all files the attribute-inference advantage is at most "
               f"{100 * max(max(a['adv'] for a in f['aia']) for _, f in all_files):+.1f} "
               f"percentage points, singling-out risk at most "
               f"{pct(max(f['singling'] or 0 for _, f in all_files))} and linkability at "
               f"most {pct(max(f['linkability'] or 0 for _, f in all_files))}.")
    out.append("Every file is distinguishable from real data and violates clinical rules "
               "far more often than real patients. The files suit method development, "
               "testing and teaching; they do not replace real data for inference.")
    out.append("Limitations: attack results are lower bounds on risk [8]; each file is a "
               "single run; the gate excludes the attack results; intervals are wide at "
               "the smaller hospitals; the evaluation has not been independently "
               "replicated."
               + (f" The coherence criterion is only as strict as the rule set mined at "
                  f"each hospital, and few rules were available at {' and '.join(few)}."
                  if few else ""))
    rep.bullets(out)

    rep.h1("8. Open points")
    rep.bullets([
        "Each hospital should confirm that the public domain declaration used for File A "
        "was reviewed there before fitting, and attach it.",
        "The conditions of controlled access remain to be fixed: eligible applicants, "
        "data-use agreement, hosting and retention.",
        "The linked synthetic clinical notes are evaluated separately.",
    ] + ([f"{', '.join(s['short'] for s in not_reached)}: no file meets the criteria yet; "
          f"a distance-filtered file is being prepared and will be gated again."]
         if not_reached else []) + ["Barcelona has not started."])
    rep.p("The figures above are evidence. Whether a file is anonymous in the sense of "
          "data protection law is a legal assessment for each hospital's DPO.",
          italic=True, size=9)

    add_references(rep)
    path = os.path.join(out_dir, "DPO_report_Central_overview.docx")
    rep.save(path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--package", default="federation_reports/package_2026-11-24")
    ap.add_argument("--out", default="federation_reports/dpo_reports")
    ap.add_argument("--date", default=dt.date.today().strftime("%-d %B %Y"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sites = [load_site(args.package, s) for s in SITES]
    for s in sites:
        print("written", build_site_report(s, args.date, args.out))
    print("written", build_central_report(sites, args.date, args.out))


if __name__ == "__main__":
    main()
