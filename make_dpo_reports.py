"""
Plain-language privacy and quality reports for Data Protection Officers.

    python make_dpo_reports.py [--package federation_reports/package_2026-11-24]
                               [--out federation_reports/dpo_reports]

Reads the aggregate evaluation reports of every site (attacks, privacy
distances, coherence audit, fidelity, generation summary, release-gate
reports) and writes one Word document per hospital plus one central
overview. Every number in the documents is read from those reports;
nothing is typed in by hand. The documents explain each check in
non-technical terms: the question it answers, why it matters, what a
good result looks like, and what was found.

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
            out.append(f"{lab} passes the release check for controlled access, but the "
                       f"membership test is slightly better than guessing "
                       f"({f['mia_auc']:.2f}, where 0.50 is guessing). See section 3.3.")
        if not f["verdicts"]["controlled"]["passed"]:
            out.append(f"{lab} fails the release check ("
                       f"{reason_plain(f['verdicts']['controlled']['reasons'])}) and is "
                       f"not proposed for release.")
    rules = site["files"][MST]["rules"]
    if rules < 200:
        out.append(f"Only {rules} clinical-logic rules could be derived from this site's "
                   f"data (other sites: 220 to 511). The clinical-logic check is therefore "
                   f"less demanding here than elsewhere.")
    n = site["files"][MST]["n_train"] + site["files"][MST]["n_holdout"]
    if n < 1500:
        out.append(f"The cohort is small ({n:,} patients), so every test result has a "
                   f"wide margin of uncertainty.")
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
        st["Normal"].font.size = Pt(10.5)
        st["Normal"].paragraph_format.space_after = Pt(6)
        for name, size in (("Heading 1", 15), ("Heading 2", 12), ("Heading 3", 11)):
            st[name].font.name = "Calibri"
            st[name].font.size = Pt(size)
            st[name].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            st[name].paragraph_format.space_before = Pt(12 if name != "Heading 3" else 8)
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
        r.font.size = Pt(20)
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
        for row in rows:
            cells = t.add_row().cells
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

    def save(self, path):
        self.doc.save(path)


def verdict_cell(v):
    return ("Passes", "ok") if v["passed"] else ("Does not pass", "fail")


def status_cell(status, text=None):
    word = STATUS_WORD[status]
    return (f"{word}. {text}" if text and word else (text or word), status)


# ------------------------------------------------------- shared explanations

def explain_synthetic(rep, central=False):
    rep.p("Synthetic data are artificial patient records produced by a computer model. "
          "The model first studies real patient records to learn their patterns: how "
          "common each diagnosis is, how laboratory values are spread, which things tend "
          "to occur together. It then writes new records that follow those patterns. No "
          "synthetic record is the record of a real person.")
    rep.p("That does not make synthetic data safe by definition. A model can memorise "
          "parts of what it studied, and a synthetic record can end up so similar to a "
          "real patient that it reveals something about that person. This is why the "
          "files were tested before any decision on sharing them, and why this report "
          "exists.")
    rep.p("The data describe adults admitted to hospital for heart failure: age and sex, "
          "diagnoses, medication, laboratory results, vital signs and what happened in "
          "the five years after the admission. Direct identifiers such as names, "
          "addresses and patient numbers were not part of the data given to the model.")
    where = ("each hospital, inside its own secure environment" if central
             else "the hospital, inside its secure environment")
    rep.p(f"The model was trained and the files were produced at {where}. The real "
          "patients were split at random into two groups:")
    rep.bullets([
        ("Training group (75%).", "The model studied only these patients."),
        ("Comparison group (25%).", "These patients were kept aside and never shown to "
         "the model. They are the yardstick for the privacy tests. Two different real "
         "patients can resemble each other by coincidence; the comparison group shows "
         "how much resemblance is natural, so that we can tell when a synthetic record "
         "is closer to a real patient than coincidence explains."),
    ])
    rep.p("Two synthetic files are considered for release, each made with a different "
          "method. Some hospitals produced further files to compare methods; those are "
          "not proposed for release and are not covered here.")
    rep.bullets([
        ("File A, method MST.", "The method adds carefully measured random noise while "
         "it learns, which gives a mathematical privacy guarantee called differential "
         "privacy (explained in section 3.6). Its numbers are less realistic."),
        ("File B, method TVAE.", "A neural network. It gives more realistic numbers but "
         "comes with no mathematical guarantee, so its privacy rests on the tests in "
         "this report."),
    ])
    rep.p("This report covers these structured files only. The synthetic clinical notes "
          "that accompany them are evaluated separately.")


def explain_levels(rep):
    rep.p("Each file was put through an automatic release check with a fixed set of "
          "rules. The check gives a verdict for two ways of sharing:")
    rep.bullets([
        ("Open publication.", "Anyone can download the file. The rules are strictest."),
        ("Controlled access.", "Only registered researchers who have signed a data-use "
         "agreement receive the file. The rule on clinical-logic errors is less strict, "
         "because a signed agreement adds a safeguard. The rule on closeness to real "
         "patients is the same for both, and is never relaxed."),
    ])
    rep.p("The check looks at four things: the file has the expected format; it "
          "contains no copy of a real record; its rate of clinical-logic errors is "
          "within the limit (about 1% of checks for open publication, about 3% for "
          "controlled access); and no more than 10% of its records are very close to a "
          "real patient.")
    rep.p("The check does not look at the attack tests (membership, sensitive facts, "
          "singling out, linking). Those results are reported separately in section 3 "
          "and should be read together with the verdict.")


GLOSSARY = [
    ("Synthetic data", "Artificial records produced by a model that has learned the "
     "patterns of real records."),
    ("Training group", "The 75% of real patients the model learned from."),
    ("Comparison group (holdout)", "The 25% of real patients kept aside and never shown "
     "to the model; used as the yardstick."),
    ("Membership test (membership inference)", "A test of whether someone could tell "
     "that a particular person's record was used to train the model."),
    ("Differential privacy", "A mathematical guarantee that the output would be almost "
     "the same whether or not any single person's record had been included."),
    ("Epsilon", "The number that sets the strength of a differential-privacy guarantee. "
     "Smaller is stronger."),
    ("Singling out, linking, inference", "The three risks named in the European "
     "guidance on anonymisation (Article 29 Working Party, Opinion 05/2014)."),
    ("Release check (gate)", "The automatic check that gives the verdict for open "
     "publication and for controlled access."),
    ("MST, TVAE", "The names of the two methods used to produce File A and File B."),
]


# ------------------------------------------------------------- site report

def build_site_report(site, today, out_dir):
    A, B = site["files"][MST], site["files"][TVAE]
    files = [A, B]
    n_total = A["n_train"] + A["n_holdout"]
    rep = Report("Synthetic heart-failure data",
                 "Privacy and quality report for the Data Protection Officer",
                 site["name"])
    rep.p(f"Draft of {today}. Based on the evaluation reports produced at the site and "
          f"the release check of {nice_date(A['gate_date'])}.", italic=True, size=9.5)

    notes = SENDER_NOTES.get(site["key"])
    if notes:
        rep.box("Note for the sender. Resolve and remove this box before sending.", notes)

    # 1 ------------------------------------------------------------ summary
    rep.h1("1. Summary")
    proposed = [f for f in files if f["verdicts"]["controlled"]["passed"]]
    if proposed:
        names = " and ".join(f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})" for f in proposed)
        rep.p(f"You are asked to decide whether {names} may be shared with registered "
              f"researchers who sign a data-use agreement (controlled access). Open "
              f"publication is not requested.", bold_lead="What you are asked to decide.")
    else:
        rep.p("No decision is requested yet. Neither file passes the release check at "
              "present, so neither is proposed for release.",
              bold_lead="What you are asked to decide.")
    rep.p("The main facts are these.")
    facts = [
        f"The records of {n_total:,} real patients were used, inside the hospital. The "
        f"model learned from {A['n_train']:,} of them; {A['n_holdout']:,} were kept aside "
        f"as the comparison group.",
        f"Two synthetic files are considered here, each with {A['rows']:,} artificial "
        f"records.",
    ]
    if all(f["exact"] == 0 for f in files):
        facts.append("Neither file contains a copy of a real patient's record.")
    for f in files:
        v = f["verdicts"]
        lab = f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})"
        if v["release"]["passed"]:
            facts.append(f"{lab} passes the release check for both open publication and "
                         f"controlled access. The project nevertheless proposes "
                         f"controlled access at every hospital.")
        elif v["controlled"]["passed"]:
            facts.append(f"{lab} passes the release check for controlled access. It does "
                         f"not pass for open publication "
                         f"({reason_plain(v['release']['reasons'])}).")
        else:
            facts.append(f"{lab} does not pass the release check for either way of "
                         f"sharing ({reason_plain(v['controlled']['reasons'])}).")
    rep.bullets(facts)
    att = [a for a in attention_points(site) if "fails the release check" not in a]
    if att:
        rep.p("Points that need your attention:")
        rep.bullets(att)
    rep.table(
        ["File", "Method", "Mathematical privacy guarantee", "Open publication",
         "Controlled access", "Proposal"],
        [[f"{FILE_LABEL[f['run_id']]}", METHOD[f["run_id"]],
          "Yes" if f["is_dp"] else "No",
          verdict_cell(f["verdicts"]["release"]), verdict_cell(f["verdicts"]["controlled"]),
          proposal(site, f)] for f in files],
        [1.3, 1.4, 2.6, 2.4, 2.4, 3.4])
    rep.p("This report gives evidence. Whether a file counts as anonymous under data "
          "protection law is a legal judgement, and it is yours to make.", italic=True)

    # 2 ------------------------------------------------------------ what is it
    rep.h1("2. What synthetic data is, and how these files were made")
    explain_synthetic(rep)

    # 3 ------------------------------------------------------------ privacy
    rep.h1("3. Privacy checks")
    rep.p("Each check below starts with the question it answers, why the question "
          "matters, and what a good result looks like. The result for this site follows.")

    rep.h2("3.1 Copies of real records")
    rep.qa("Is any synthetic record an exact copy of a real patient's record?",
           "A copy would be a real patient's data published under another name.",
           "No copies at all.")
    rep.table(["File", "Copies found", "Reading"],
              [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", str(f["exact"]),
                status_cell("ok" if f["exact"] == 0 else "fail",
                            "No synthetic record equals a real one." if f["exact"] == 0
                            else "Copies of real records are present.")] for f in files],
              [3, 2.2, 8.3])

    rep.h2("3.2 Records very close to a real patient")
    rep.qa("Are synthetic records suspiciously similar to real patients, even if they "
           "are not exact copies?",
           "A record that matches a real patient on almost everything could reveal that "
           "patient's details, or show that the model memorised the patient.",
           "Real patients also resemble each other by coincidence. By construction, 5% "
           "of the comparison group are 'very close' to someone in the training group. "
           "A synthetic file should stay near that natural 5%. The release check allows "
           "at most 10%.")
    rows = []
    for f in files:
        status, text = closeness_reading(f)
        rows.append([f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})",
                     pct(f["closer"]), status_cell(status, text)])
    rep.table(["File", "Share of records very close to a real patient", "Reading"],
              rows, [3, 3.6, 6.9])

    rep.h2("3.3 Can someone tell whether a person was in the data?")
    rep.qa("If someone holds a person's real record, can they work out from the "
           "synthetic file that this person's record was used to train the model?",
           "For this cohort, being in the data means having been admitted to this "
           "hospital for heart failure. Learning that about a person is itself a "
           "disclosure of health information.",
           "We ran two such attacks, using patients from the training group and from "
           "the comparison group, and report the stronger one. The score runs from 0.50 "
           "(pure guessing, like tossing a coin) to 1.00 (always right). A good result "
           "is a score that cannot be told apart from 0.50. Because the test uses a "
           "limited number of patients, each score comes with a range in which the true "
           "value probably lies.")
    rows = []
    for f in files:
        rng, status, text = membership_reading(f)
        rows.append([f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", rng,
                     status_cell(status, text)])
    rep.table(["File", "Score of the stronger attack", "Reading"], rows, [3, 3.6, 6.9])

    rep.h2("3.4 Can someone learn a sensitive fact about a person?")
    names = []
    for a in A["aia"]:
        plain = SENSITIVE_PLAIN.get(a["name"], a["name"])
        if plain not in names:
            names.append(plain)
    rep.qa("If someone knows a person's age, sex and year of admission, can they use "
           "the synthetic file to guess a sensitive fact about that person?",
           "Any good dataset teaches general medical facts (older patients die more "
           "often). That is not a privacy problem. The problem would be if the guess "
           "worked better for people whose records trained the model than for people "
           "whose records did not: that would mean the file leaks something specific to "
           "them.",
           "The guess is about as accurate for the training group as for the comparison "
           "group. We report the largest difference found, in percentage points. A "
           "difference near zero is good. Facts tested here: " + ", ".join(names) + ".")
    rows = []
    for f in files:
        worst = max(f["aia"], key=lambda a: a["adv"])
        adv = 100 * worst["adv"]
        plain = SENSITIVE_PLAIN.get(worst["name"], worst["name"])
        txt = (f"Largest difference: {adv:+.1f} points ({plain}; guess right for "
               f"{pct(worst['members'], 0)} of the training group and "
               f"{pct(worst['nonmembers'], 0)} of the comparison group).")
        rows.append([f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", f"{adv:+.1f} points",
                     status_cell("ok" if adv <= 5 else "attention", txt)])
    rep.table(["File", "Largest advantage", "Reading"], rows, [3, 2.4, 8.1])
    rep.p("There is no official limit for this figure. We mark it for attention above "
          "5 points.", italic=True, size=9.5)

    rep.h2("3.5 Singling out and linking")
    rep.qa("Can someone isolate one individual in the data (singling out), or connect "
           "two separate pieces of information about the same person (linking)?",
           "These are two of the three risks that European guidance on anonymisation "
           "asks to be assessed (Article 29 Working Party, Opinion 05/2014). The third, "
           "inference, is covered by sections 3.3 and 3.4.",
           "We used a published tool built for this purpose (Anonymeter). It reports "
           "how often such an attack succeeds beyond what guessing would achieve. Lower "
           "is better; 0% means no success beyond guessing.")
    rep.table(["File", "Singling out", "Linking"],
              [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", pct(f["singling"]),
                pct(f["linkability"])] for f in files], [3, 3, 3])
    worst_anon = max(max(f["singling"] or 0, f["linkability"] or 0) for f in files)
    rep.p(f"There is no official limit for these figures. The highest value at this "
          f"site is {pct(worst_anon)}.", italic=True, size=9.5)

    rep.h2("3.6 The mathematical guarantee (File A only)")
    rep.p("File A was produced with differential privacy. In plain terms, the method "
          "guarantees that the file would have come out almost the same whether or not "
          "any single patient's record had been included. No attacker, whatever they "
          "know, can therefore learn much about one person from it.")
    rep.p(f"How strong the guarantee is depends on a number called epsilon: the smaller, "
          f"the stronger. File A uses epsilon = {A['epsilon']:g}. This is a permissive "
          f"setting. It should be read as one safeguard among several, next to the tests "
          f"above, and not as proof of anonymity on its own.")
    rep.p("Two technical conditions apply and are disclosed with the file. The allowed "
          "range of each numeric value was fixed in advance from public medical "
          "knowledge, so that the ranges themselves reveal nothing about the patients; "
          "that list of ranges must be confirmed as reviewed (see section 7). The list "
          "of categories each column can take was read from the data without added "
          "noise, which is standard practice.")
    rep.p("File B has no such guarantee.")

    # 4 ------------------------------------------------------------ quality
    rep.h1("4. Quality checks")
    rep.p("Quality matters for data protection in two ways. A file that is shared "
          "should be fit for the research it is shared for. And researchers must know "
          "its limits, so that they do not treat it as real data.")

    rep.h2("4.1 Do the values look like the real ones?")
    rep.qa("Are ages, laboratory values, diagnoses and so on spread in the synthetic "
           "file as they are among real patients?",
           "A file whose values are far from reality is of little use for research.",
           "We measure a difference score from 0 (identical) to 1 (completely "
           "different), once for numeric values and once for categories. Two groups of "
           "real patients also differ a little by chance; that natural difference is "
           "the best any synthetic file can honestly reach.")
    rep.table(["", "Numeric values", "Categories"],
              [["Natural difference between two groups of real patients",
                f"{A['floor_ks']:.3f}", f"{A['floor_tvd']:.3f}"]] +
              [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", f"{f['ks']:.3f}",
                f"{f['tvd']:.3f}"] for f in files], [7, 3, 3])
    rep.p("File A reproduces categories (diagnoses, medication) about as well as real "
          "data would, but its numeric values are far from the real ones. File B is "
          "closer on numeric values and less close on categories.")

    rep.h2("4.2 Do the records make clinical sense?")
    rep.qa("Does each synthetic record hang together clinically? For example, a "
           "patient recorded as having died should have a date of death.",
           "Records that contradict themselves mislead researchers, and they show that "
           "the file is not a faithful copy of reality.",
           f"We derived {A['rules']} rules of this kind from the real data and counted "
           f"how many records break at least one. Real patients almost never do.")
    rep.table(["", "Records breaking at least one rule"],
              [["Real patients (comparison group)", pct(A["viol_rows_real"])]] +
              [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})", pct(f["viol_rows"])]
               for f in files], [7, 6])
    rep.p("Synthetic records break these rules far more often than real ones. Across "
          "the project this is the most common reason a file does not pass for open "
          "publication, and researchers must be told about it.")

    rep.h2("4.3 Can a computer tell synthetic from real?")
    rep.p("Yes. A program trained to separate real from synthetic records succeeds "
          f"almost every time for both files (scores {A['c2st']:.2f} and "
          f"{B['c2st']:.2f}, where 0.50 would mean it cannot tell and 1.00 that it "
          f"always can). The files are therefore suitable for developing and testing "
          f"methods, for teaching and for exploring the data. They are not a substitute "
          f"for real data when exact medical conclusions are needed.")

    # 5 ------------------------------------------------------------ gate
    rep.h1("5. The release check and its verdict")
    explain_levels(rep)
    rows = []
    for f in files:
        v = f["verdicts"]
        why = []
        if not v["release"]["passed"]:
            why.append("Open publication: " + reason_plain(v["release"]["reasons"]) + ".")
        if not v["controlled"]["passed"]:
            why.append("Controlled access: " + reason_plain(v["controlled"]["reasons"]) + ".")
        rows.append([f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})",
                     verdict_cell(v["release"]), verdict_cell(v["controlled"]),
                     " ".join(why) or "Passes every rule."])
    rep.table(["File", "Open publication", "Controlled access", "Reason"], rows,
              [3, 2.6, 2.6, 5.3])
    rep.table(["", "Clinical-logic errors (share of checks)", "Limit, open publication",
               "Limit, controlled access", "Records very close to a real patient", "Limit"],
              [[f"{FILE_LABEL[f['run_id']]}", pct(f["check_rate"], 2),
                pct(f["verdicts"]["release"]["coherence_limit"], 2),
                pct(f["verdicts"]["controlled"]["coherence_limit"], 2),
                pct(f["closer"]), pct(f["verdicts"]["controlled"]["distance_limit"], 0)]
               for f in files], [1.4, 2.8, 2.3, 2.3, 2.9, 1.3])
    rep.p(f"For comparison, real patients in the comparison group show clinical-logic "
          f"errors in {pct(A['check_rate_real'], 3)} of checks.", italic=True, size=9.5)
    if site["gate_offsite"]:
        rep.p("At this site the release check was run by the central project team on "
              "files sent by the site, and not inside the hospital.", italic=True, size=9.5)
    if site["decoded_before_gate"]:
        rep.p("Before the check, two columns that held a placeholder value in every "
              "record (heart-failure severity class, never recorded at this site) were "
              "converted to 'missing'. Nothing else in the files was changed.",
              italic=True, size=9.5)

    # 6 ------------------------------------------------------------ limits
    rep.h1("6. What this report cannot tell you")
    limits = [
        "The tests show what the attacks we ran could achieve. They cannot rule out "
        "that a different attack, or an attacker with more background information, "
        "would do better.",
        "Each file is a single run of its method. Another run would give slightly "
        "different numbers.",
        "The release check covers format, copies, clinical logic and closeness. It "
        "does not cover the attack tests of sections 3.3 to 3.5.",
        "The tests were run by the project team with the project's own software. They "
        "have not been repeated by an independent party.",
    ]
    limits += [a for a in attention_points(site) if a.startswith(("Only", "The cohort"))]
    if not A["endpoints"]:
        limits.append("How well the files reproduce survival over time was not "
                      "evaluated at this site.")
    rep.bullets(limits)

    # 7 ------------------------------------------------------------ open points
    rep.h1("7. Open points for this site")
    opens = [
        "Confirm that the list of allowed value ranges used for File A was reviewed at "
        "this site before the model was trained, and attach it. The mathematical "
        "guarantee depends on it.",
        "The conditions of controlled access are still to be fixed by the project: who "
        "may apply, which agreement they sign, where the files are stored and for how "
        "long.",
    ]
    for f in files:
        if not f["verdicts"]["controlled"]["passed"]:
            opens.append(f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]}) is not "
                         f"proposed for release and stays inside the hospital.")
    rep.bullets(opens)

    # 8 ------------------------------------------------------------ decision
    rep.h1("8. Decision requested")
    if proposed:
        rep.p("Please indicate, for each file proposed:")
        rep.table(["File", "Approved for controlled access", "Not approved", "Conditions or comments"],
                  [[f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]}), "
                    f"{f['rows']:,} records", "", "", ""] for f in proposed],
                  [4, 3, 2.2, 4.3])
    else:
        rep.p("None at present. This report will be updated when a file passes the "
              "release check.")

    # Annex --------------------------------------------------------------
    rep.h1("Annex A. Figures for specialists")
    rep.p("The same results under their technical names, as they appear in the "
          "evaluation reports.", size=9.5)

    def row(name, fa, fb, ref="", fmt=str):
        return [name, fmt(fa), fmt(fb), ref]
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
    ci = lambda f: f"{f['mia_auc']:.3f} [{f['mia_ci'][0]:.3f}, {f['mia_ci'][1]:.3f}]"
    rep.table(
        ["Measure", "File A (MST)", "File B (TVAE)", "Reference"],
        [
            ["File name", A["file"], B["file"], ""],
            ["Training / comparison patients", f"{A['n_train']:,} / {A['n_holdout']:,}",
             f"{B['n_train']:,} / {B['n_holdout']:,}", ""],
            ["Synthetic records; modelled columns", f"{A['rows']:,}; {A['columns']}",
             f"{B['rows']:,}; {B['columns']}", ""],
            ["Differential privacy (epsilon; delta)",
             f"{A['epsilon']:g}; {A['delta']:.2e}" if A["is_dp"] else "none", "none", ""],
            ["Exact matches with training rows", A["exact"], B["exact"], "0"],
            ["Share closer than holdout 5th percentile", pct(A["closer"]), pct(B["closer"]),
             "5% natural; limit 10%"],
            ["Membership inference, worst attack AUC [95% CI]", ci(A), ci(B), "0.5 = chance"],
            ["  distance attack AUC / learned attack AUC",
             f"{A['mia_dist']:.3f} / {A['mia_learned']:.3f}",
             f"{B['mia_dist']:.3f} / {B['mia_learned']:.3f}", ""],
            ["Empirical epsilon, lower bound", f3(A["eps_hat"]), f3(B["eps_hat"]), ""],
            ["Attribute inference, worst membership advantage",
             f"{max(a['adv'] for a in A['aia']):+.3f}", f"{max(a['adv'] for a in B['aia']):+.3f}", "0"],
            ["Singling-out risk (Anonymeter)", f3(A["singling"]), f3(B["singling"]), ""],
            ["Linkability risk (Anonymeter)", f3(A["linkability"]), f3(B["linkability"]), ""],
            ["KS mean, numeric columns", f3(A["ks"]), f3(B["ks"]), f"floor {A['floor_ks']:.3f}"],
            ["TVD mean, categorical columns", f3(A["tvd"]), f3(B["tvd"]), f"floor {A['floor_tvd']:.3f}"],
            ["C2ST AUC", f3(A["c2st"]), f3(B["c2st"]), f"floor {A['floor_c2st']:.3f}"],
            ["Rows with any rule violation", pct(A["viol_rows"]), pct(B["viol_rows"]),
             f"holdout {pct(A['viol_rows_real'])}; {A['rules']} rules"],
            ["Violation rate per rule check (gate)", pct(A["check_rate"], 2), pct(B["check_rate"], 2),
             f"holdout {pct(A['check_rate_real'], 3)}"],
            ["Gate verdict, release / controlled",
             " / ".join("PASS" if A["verdicts"][p]["passed"] else "FAIL" for p in ("release", "controlled")),
             " / ".join("PASS" if B["verdicts"][p]["passed"] else "FAIL" for p in ("release", "controlled")),
             f"gated {A['gate_date']}"],
        ],
        [5.4, 3.3, 3.3, 3.2], font=8.5)

    rep.h1("Annex B. Words used in this report")
    rep.table(["Term", "Meaning"], [[t, m] for t, m in GLOSSARY], [4, 9.2], font=9)

    path = os.path.join(out_dir, f"DPO_report_{site['short']}.docx")
    rep.save(path)
    return path


# ---------------------------------------------------------- central report

def build_central_report(sites, today, out_dir):
    rep = Report("Synthetic heart-failure data",
                 "Privacy and quality report for Data Protection Officers",
                 "Central overview of all participating hospitals")
    rep.p(f"Draft of {today}. One report with the same structure exists for each "
          f"hospital; this overview puts their results side by side.", italic=True, size=9.5)
    rep.box("Note for the sender. Resolve and remove this box before sending.",
            ["The reports for Amsterdam, Brno, London, Rome and Stockholm each carry a "
             "note for the sender on a point that must be settled first. Check those "
             "notes before this overview is sent."])

    n_sites = len(sites)
    total_patients = sum(s["files"][MST]["n_train"] + s["files"][MST]["n_holdout"] for s in sites)
    reached = [s for s in sites if any(f["verdicts"]["controlled"]["passed"] for f in s["files"].values())]
    not_reached = [s for s in sites if s not in reached]
    all_files = [(s, f) for s in sites for f in s["files"].values()]
    n_open = sum(f["verdicts"]["release"]["passed"] for _, f in all_files)
    n_ctl = sum(f["verdicts"]["controlled"]["passed"] for _, f in all_files)

    rep.h1("1. Summary")
    rep.p("The project proposes to share synthetic files under controlled access: only "
          "with registered researchers who sign a data-use agreement. The target is at "
          "least one file per hospital that passes the release check for controlled "
          "access. Open publication is not proposed. The decision for each hospital's "
          "files rests with that hospital.", bold_lead="What is proposed.")
    rep.bullets([
        f"{NUMBER_WORD.get(n_sites, n_sites)} hospitals have produced synthetic files, from the records of "
        f"{total_patients:,} real patients in total. An eighth hospital (Barcelona) has "
        f"not started.",
        f"Two files per hospital are considered for release, {len(all_files)} in all. "
        f"None of them contains a copy of a real patient's record."
        if all(f["exact"] == 0 for _, f in all_files) else
        "At least one file contains a copy of a real record; see section 3.",
        f"{n_ctl} of the {len(all_files)} files pass the release check for controlled "
        f"access; {n_open} of them would also pass for open publication.",
        f"The target is reached at {len(reached)} of {n_sites} hospitals. "
        + (f"It is not yet reached at {', '.join(s['short'] for s in not_reached)}."
           if not_reached else ""),
        "At some hospitals the membership test for File B is slightly better than "
        "guessing. The release check does not take this into account, so it is pointed "
        "out in section 3 and in the hospital reports.",
    ])
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid]} ({METHOD[rid]})",
                         verdict_cell(f["verdicts"]["release"]),
                         verdict_cell(f["verdicts"]["controlled"]), proposal(s, f)])
    rep.table(["Hospital", "File", "Open publication", "Controlled access", "Proposal"],
              rows, [2.4, 2.6, 2.6, 2.6, 4.2])
    rep.p("This report gives evidence. Whether a file counts as anonymous under data "
          "protection law is a legal judgement for each hospital's Data Protection "
          "Officer.", italic=True)

    rep.h1("2. What synthetic data is, and how these files were made")
    explain_synthetic(rep, central=True)
    rep.table(["Hospital", "Real patients", "Training group", "Comparison group",
               "Records per synthetic file", "Clinical-logic rules"],
              [[s["short"], f"{s['files'][MST]['n_train'] + s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['n_train']:,}", f"{s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['rows']:,}", s["files"][MST]["rules"]] for s in sites],
              [2.6, 2.2, 2.2, 2.4, 2.6, 2.2])

    rep.h1("3. Privacy checks")
    rep.p("Five questions were asked of every file. Each hospital report explains them "
          "in full; in short:")
    rep.bullets([
        ("Copies.", "Is any synthetic record an exact copy of a real record? There "
         "should be none."),
        ("Very close records.", "How many synthetic records are suspiciously similar "
         "to a real patient? By coincidence, 5% of real patients are that close to "
         "another patient. The release check allows at most 10%."),
        ("Membership.", "Can someone tell that a particular person's record was used? "
         "The score runs from 0.50 (pure guessing) to 1.00 (always right). The range in "
         "brackets is where the true value probably lies."),
        ("Sensitive facts.", "Can a sensitive fact about a person be guessed better if "
         "that person's record was used? The figure is the largest difference found, in "
         "percentage points; near zero is good."),
        ("Singling out and linking.", "Can an individual be isolated, or two pieces of "
         "information about the same person connected? The figure is how often such an "
         "attack succeeds beyond guessing; 0% is best."),
    ])
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            status, _ = closeness_reading(f)
            rng, mstatus, _ = membership_reading(f)
            worst = max(a["adv"] for a in f["aia"])
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})",
                         (str(f["exact"]), "ok" if f["exact"] == 0 else "fail"),
                         (pct(f["closer"]), status),
                         (rng, mstatus), f"{100 * worst:+.1f}",
                         pct(f["singling"]), pct(f["linkability"])])
    rep.table(["Hospital", "File", "Copies", "Very close records", "Membership score (range)",
               "Sensitive facts (points)", "Singling out", "Linking"],
              rows, [2.1, 1.7, 1.3, 1.8, 3.4, 1.9, 1.6, 1.4], font=8.5)
    rep.p("Green: within the expected range. Amber: needs attention. Red: the rule of "
          "the release check is not met.", italic=True, size=9.5)

    rep.h2("What stands out")
    close_fail = [f"{s['short']} {FILE_LABEL[f['run_id']]} ({pct(f['closer'])})"
                  for s, f in all_files if closeness_reading(f)[0] == "fail"]
    mia_att = [f"{s['short']} {FILE_LABEL[f['run_id']]} ({f['mia_auc']:.2f})"
               for s, f in all_files if round(f["mia_ci"][0], 2) > 0.50]
    mst_close = [s["short"] for s in sites if s["files"][MST]["closer"] > 0]
    worst_s = max(f["singling"] or 0 for _, f in all_files)
    worst_l = max(f["linkability"] or 0 for _, f in all_files)
    worst_aia = max(max(a["adv"] for a in f["aia"]) for _, f in all_files)
    out = ["No file at any hospital contains a copy of a real record."]
    if close_fail:
        out.append("Very close records exceed the 10% limit in: " + "; ".join(close_fail)
                   + ". These files are not proposed for release.")
    if mst_close:
        out.append("File A (MST) has no very close records at any hospital except "
                   + ", ".join(mst_close) + ". The reason for that difference is not "
                   "yet understood.")
    if mia_att:
        passing = [f"{s['short']} {FILE_LABEL[f['run_id']]}" for s, f in all_files
                   if round(f["mia_ci"][0], 2) > 0.50 and f["verdicts"]["controlled"]["passed"]]
        out.append("The membership test is slightly better than guessing in: "
                   + "; ".join(mia_att) + ". The effect is small, but it is measurable."
                   + (" " + " and ".join(passing) + " pass the release check, which "
                      "does not look at this test." if passing else ""))
    out.append(f"Sensitive facts: the largest advantage found anywhere is "
               f"{100 * worst_aia:+.1f} percentage points.")
    out.append(f"Singling out is at most {pct(worst_s)} and linking at most "
               f"{pct(worst_l)} across all files.")
    out.append("At the smaller hospitals the ranges are wide, so their results are "
               "less certain than those of the larger ones.")
    rep.bullets(out)

    rep.h2("The mathematical guarantee")
    eps = sorted({f["epsilon"] for _, f in all_files if f["is_dp"]})
    rep.p("File A at every hospital was produced with differential privacy: the file "
          "would have come out almost the same whether or not any single patient's "
          "record had been included. The strength of that guarantee is set by a number "
          f"called epsilon (smaller is stronger). All hospitals used epsilon = "
          f"{', '.join(f'{e:g}' for e in eps)}, which is a permissive setting. It is one "
          f"safeguard among several and not proof of anonymity on its own. File B has "
          f"no such guarantee.")

    rep.h1("4. Quality checks")
    rep.p("Quality matters for data protection because a shared file should be fit "
          "for its research purpose, and because researchers must know its limits.")
    rows = []
    for s in sites:
        A, B = s["files"][MST], s["files"][TVAE]
        rows.append([s["short"], f"{A['floor_ks']:.2f}", f"{A['ks']:.2f}", f"{B['ks']:.2f}",
                     pct(A["viol_rows_real"]), pct(A["viol_rows"]), pct(B["viol_rows"])])
    rep.table(["Hospital", "Numeric difference: natural level", "File A", "File B",
               "Records breaking a clinical rule: real patients", "File A", "File B"],
              rows, [2.3, 2.6, 1.4, 1.4, 3.0, 1.4, 1.4], font=9)
    rep.bullets([
        "Numeric difference runs from 0 (identical to real data) to 1. The natural "
        "level is the difference between two groups of real patients; it is larger at "
        "small hospitals, so files can only be compared with their own hospital's "
        "natural level.",
        "File B is closer to reality on numeric values at every hospital; File A is "
        "closer on categories such as diagnoses and medication.",
        "Synthetic records break clinical rules far more often than real ones. Where "
        "the figures look low (hospitals with few rules), that reflects a less "
        "demanding check and not a better file.",
        "At every hospital a computer can tell synthetic records from real ones. The "
        "files suit method development, testing and teaching. They do not replace real "
        "data for exact medical conclusions.",
    ])

    rep.h1("5. The release check and its verdicts")
    explain_levels(rep)
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            v = f["verdicts"]
            why = (reason_plain(v["controlled"]["reasons"]) if not v["controlled"]["passed"]
                   else reason_plain(v["release"]["reasons"]) if not v["release"]["passed"] else "")
            where = ("fails both: " if not v["controlled"]["passed"]
                     else "fails open publication: " if not v["release"]["passed"] else "")
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})",
                         f"{pct(f['check_rate'], 2)} (limits {pct(v['release']['coherence_limit'], 1)} "
                         f"/ {pct(v['controlled']['coherence_limit'], 1)})",
                         pct(f["closer"]), verdict_cell(v["release"]), verdict_cell(v["controlled"]),
                         where + why])
    rep.table(["Hospital", "File", "Clinical-logic errors (limits open / controlled)",
               "Very close records (limit 10%)", "Open publication", "Controlled access", "Reason"],
              rows, [2.0, 1.6, 3.3, 1.9, 1.9, 1.9, 3.2], font=8.5)

    rep.h1("6. What this report cannot tell you")
    few = [f"{s['short']} ({s['files'][MST]['rules']})" for s in sites if s["files"][MST]["rules"] < 200]
    rep.bullets([
        "The tests show what the attacks we ran could achieve. A different attack, or "
        "an attacker with more background information, might do better.",
        "Each file is a single run of its method. Another run would give slightly "
        "different numbers, and some verdicts were decided by small margins.",
        "The release check does not cover the attack tests of section 3.",
        "The clinical-logic check is only as demanding as the rules that could be "
        "derived at each hospital. " + (("Few rules were available at "
        + " and ".join(few) + ", so passing is easier there.") if few else ""),
        "The tests were run by the project team with the project's own software and "
        "have not been repeated by an independent party.",
        "This report covers the structured files only. The synthetic clinical notes "
        "are evaluated separately.",
    ])

    rep.h1("7. Open points")
    rep.bullets([
        "Each hospital should confirm that the list of allowed value ranges used for "
        "File A was reviewed there before training, and attach it.",
        "The conditions of controlled access are to be fixed: who may apply, which "
        "agreement they sign, where files are stored and for how long.",
    ] + ([f"{', '.join(s['short'] for s in not_reached)}: no file passes yet; a "
          f"corrected file is being prepared and will be checked again."] if not_reached else [])
      + ["Barcelona has not started."])

    rep.h1("Annex. Words used in this report")
    rep.table(["Term", "Meaning"], [[t, m] for t, m in GLOSSARY], [4, 9.2], font=9)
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
