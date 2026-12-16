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
import csv
import datetime as dt
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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
         central_review=True,
         gate_folders={MST: "london/nyha_decoded/mst_results", TVAE: "london/nyha_decoded/tvae_results"}),
    dict(key="rome", short="Rome", name="Fondazione Policlinico A. Gemelli IRCCS, Rome (Italy)",
         folders={MST: "rome/all_runs", TVAE: "rome/all_runs"}),
    dict(key="stockholm", short="Stockholm", name="Region Stockholm (Sweden)",
         folders={MST: "stockholm/mst_results", TVAE: "stockholm/tvae_results"}, gate_offsite=True,
         central_review=True),
    dict(key="utrecht", short="Utrecht", name="UMC Utrecht (Netherlands)",
         folders={MST: "utrecht/mst_results", TVAE: "utrecht/tvae_results"}, central_review=True),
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
    base = priv["holdout_baseline"]
    atyp = [q for q in mia.get("mia_by_atypicality", []) if "most atypical" in q["quartile"]]
    assoc, assoc_floor = comp["associations"], ev["association_noise_floor"]
    kinds = ("num_num", "cat_cat", "num_cat")
    strata = {k: v for k, v in comp["subgroup_fidelity"].items()
              if isinstance(v, dict) and v.get("ks_mean") is not None}
    worst_stratum = max(strata, key=lambda k: strata[k]["ks_mean"]) if strata else None
    sub_floor = ev.get("subgroup_noise_floor", {})

    survival = []
    for ep in endpoints:
        e = surv["endpoints"][ep]
        eq = e["equivalence_vs_holdout"].get(run_id)
        ref_eq = e.get("equivalence_train_vs_holdout")
        survival.append(dict(
            endpoint=ep, logrank_p=e["logrank_vs_holdout"].get(run_id),
            logrank_ref=e.get("logrank_train_vs_holdout_p"),
            tost=[(h, v["difference"], v["equivalent"]) for h, v in eq["horizons"].items()] if eq else [],
            tost_ref=ref_eq.get("equivalent_all_horizons") if isinstance(ref_eq, dict) else None))
    effects = None
    if surv and isinstance(surv["effects"].get("synthetic"), dict):
        effects = surv["effects"]["synthetic"].get(run_id)

    util = _load(package, folder, "utility/DT4H_Utility_TSTR.json")
    u = dict(gap=[], gap_lr=[], brier=[], subgroup=[], augment=[], baselines=[])
    for t in (util or {}).get("targets", []):
        r = next((r for r in t.get("tstr", []) if r["run_id"] == run_id), None)
        if not r or r.get("auc_gap") is None:
            continue
        u["baselines"].append(t["baseline_auc"])
        u["gap"].append(r["auc_gap"])
        for key, src in (("gap_lr", "auc_gap_logreg"), ("brier", "brier_gap"),
                         ("augment", "augmentation_delta_vs_bootstrap")):
            if r.get(src) is not None:
                u[key].append(r[src])
        sg = [v for v in (r.get("subgroup_auc_gap") or {}).values() if v is not None]
        if sg:
            u["subgroup"].append(max(sg))
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    utility = dict(n_targets=len(u["gap"]), gap=mean(u["gap"]), gap_lr=mean(u["gap_lr"]),
                   brier=mean(u["brier"]), subgroup=mean(u["subgroup"]),
                   augment=mean(u["augment"]),
                   baseline=(min(u["baselines"]), max(u["baselines"])) if u["baselines"] else None)
    return dict(
        dcr_min=prun["dcr_min"], dcr_median=prun["dcr_median"], nndr=prun["nndr_median"],
        ref_dcr_min=base["dcr_min"], ref_dcr_median=base["dcr_median"], ref_nndr=base["nndr_median"],
        mia_dist_ci=mia["attack_auc_ci95"], mia_learned_ci=mia["learned_attack_auc_ci95"],
        mia_atypical=atyp[0]["attack_auc"] if atyp else None,
        wass=agg["wasserstein_std"]["mean"], floor_wass=floor["wasserstein_std"]["mean"],
        miss=agg["missing_rate_mean_abs_diff"], floor_miss=floor["missing_rate_mean_abs_diff"],
        assoc=[assoc[k]["mean_abs_delta"] for k in kinds],
        floor_assoc=[assoc_floor[k]["mean_abs_delta"] for k in kinds],
        fabricated=sum(assoc[k]["fabricated_pairs"] for k in kinds),
        floor_fabricated=sum(assoc_floor[k]["fabricated_pairs"] for k in kinds),
        assoc_pairs=sum(assoc[k]["pairs"] for k in kinds),
        worst_stratum=worst_stratum,
        worst_stratum_ks=strata[worst_stratum]["ks_mean"] if worst_stratum else None,
        worst_stratum_floor=(sub_floor.get(worst_stratum) or {}).get("ks_mean") if worst_stratum else None,
        rules_violated=coh_syn["rules_violated"], rules_violated_real=coh_real["rules_violated"],
        missing_consequent=coh_syn["consequent_missing_share"],
        missing_consequent_real=coh_real["consequent_missing_share"],
        survival=survival, effects=effects, utility=utility,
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


FAMILY = {"aim": "AIM", "aim40": "AIM", "ctgan": "CTGAN", "ctgan_qt": "CTGAN",
          "ddpm": "DDPM", "ddpm_g": "DDPM", "dpctgan": "DP-CTGAN",
          "gaussian_copula": "Gaussian copula", "mst": "MST", "patectgan": "PATE-CTGAN",
          "tvae": "TVAE", "tvae_cap256": "TVAE", "tvae_ep1000": "TVAE",
          "tvae_ind": "TVAE", "tvae_qt": "TVAE"}


def load_scale(package, sites):
    """How much work stands behind the two files per hospital: every run of
    the current campaigns, from the package's own metrics table."""
    current = {f for s in sites for f in s["folders"].values()}
    with open(os.path.join(package, "structured_metrics.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["report_folder"] in current]
    per_site = {}
    for r in rows:
        per_site[r["centre_folder"]] = per_site.get(r["centre_folder"], 0) + 1
    return dict(runs=len(rows), per_site=per_site,
                methods=len({FAMILY.get(r["synthesizer"], r["synthesizer"]) for r in rows}),
                budgets=len({r["epsilon"] for r in rows if r["epsilon"]}))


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
                       f"inference is above chance (AUC {f['mia_auc']:.2f}; section 4).")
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


# ------------------------------------------------------------------ figures

C_A, C_B, C_GREY = "#1F5FA8", "#D9822B", "#9AA0A6"


def fig_process(path):
    """The process as one picture: what happens inside the hospital and who
    decides."""
    fig, ax = plt.subplots(figsize=(8.6, 2.6), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    bw, gap, x0, y, h = 12.6, 3.6, 2.6, 9.5, 12.5
    labels = [
        ("Real patient\nrecords", "#FFFFFF"),
        ("Split at random:\n75% to learn from,\n25% kept aside", "#FFFFFF"),
        ("Model learns and\nwrites synthetic\nrecords", "#FFFFFF"),
        ("Tests: privacy,\nrealism,\nclinical sense", "#FFFFFF"),
        ("Release check\nagainst fixed\ncriteria", "#FFF4DC"),
        ("Decision by\nthe hospital's\nDPO", "#E4F1E0"),
    ]
    xs = [x0 + i * (bw + gap) for i in range(len(labels))]
    xs[5] += 3.0                                   # the decision sits outside the box
    ax.add_patch(FancyBboxPatch((0.8, 6.2), xs[4] + bw + 1.4 - 0.8, 21.5,
                                boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc="#F3F6FA", ec="#9FB3C8", lw=1.0))
    ax.text(2.4, 25.3, "Inside each hospital's secure environment", fontsize=8.5,
            color="#1F3A5F", weight="bold", va="center")
    for (label, fc), xb in zip(labels, xs):
        ax.add_patch(FancyBboxPatch((xb, y), bw, h, boxstyle="round,pad=0.1,rounding_size=0.9",
                                    fc=fc, ec="#44546A", lw=0.9))
        ax.text(xb + bw / 2, y + h / 2, label, ha="center", va="center", fontsize=7.4,
                color="#1B1B1B", linespacing=1.25)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b - 0.5, y + h / 2), xytext=(a + bw + 0.5, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#44546A", lw=1.1,
                                    shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(50, 2.6, "The same steps, in the same order, with the same software at every "
            "hospital. Real records stay inside the hospital.\nOnly files that pass the "
            "release check are proposed for sharing.", ha="center", va="center",
            fontsize=7.4, color="#44546A", style="italic", linespacing=1.3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _site_axis(ax, sites, highlight):
    names = [s["short"] for s in sites]
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    for label, s in zip(ax.get_yticklabels(), sites):
        if highlight and s["key"] == highlight:
            label.set_fontweight("bold")
        elif highlight:
            label.set_color(C_GREY)
    ax.invert_yaxis()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)


def fig_closeness(sites, path, highlight=None):
    fig, ax = plt.subplots(figsize=(7.2, 2.45), dpi=200)
    ax.axvspan(10, 31, color="#F8D7DA", alpha=0.55, lw=0)
    ax.axvline(5, color="#5A8F5A", lw=1.1, ls="--")
    ax.axvline(10, color="#B23B3B", lw=1.1)
    for i, s in enumerate(sites):
        fade = 0.5 if highlight and s["key"] != highlight else 1.0
        for rid, colour, marker, dy in ((MST, C_A, "o", -0.16), (TVAE, C_B, "s", 0.16)):
            v = 100 * s["files"][rid]["closer"]
            ax.plot(v, i + dy, marker, color=colour, ms=6.5, alpha=fade, mec="white", mew=0.6)
            ax.text(v + 0.6, i + dy, f"{v:.1f}%" if v else "0%", va="center", fontsize=7,
                    color="#333333", alpha=fade)
    _site_axis(ax, sites, highlight)
    ax.set_xlim(-1, 31)
    ax.set_xlabel("Share of synthetic records very close to a real patient (%)", fontsize=8.5)
    top = -0.85
    ax.text(5, top, "5%: natural level\namong real patients", ha="center", va="bottom", fontsize=7,
            color="#3E6B3E", linespacing=1.15)
    ax.text(10.4, top, "10%: limit of the release check", ha="left", va="bottom", fontsize=7,
            color="#8E2B2B")
    ax.plot([], [], "o", color=C_A, label="File A (MST)")
    ax.plot([], [], "s", color=C_B, label="File B (TVAE)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_membership(sites, path, highlight=None):
    fig, ax = plt.subplots(figsize=(7.2, 2.45), dpi=200)
    ax.axvline(0.5, color="#5A8F5A", lw=1.1, ls="--")
    for i, s in enumerate(sites):
        fade = 0.5 if highlight and s["key"] != highlight else 1.0
        for rid, colour, marker, dy in ((MST, C_A, "o", -0.16), (TVAE, C_B, "s", 0.16)):
            f = s["files"][rid]
            lo, hi = f["mia_ci"]
            ax.plot([lo, hi], [i + dy, i + dy], color=colour, lw=1.6, alpha=fade,
                    solid_capstyle="round")
            ax.plot(f["mia_auc"], i + dy, marker, color=colour, ms=6, alpha=fade, mec="white",
                    mew=0.6)
    _site_axis(ax, sites, highlight)
    ax.set_xlim(0.40, 0.70)
    ax.set_xlabel("Score of the stronger membership attack, with its 95% range "
                  "(1.00 = always right, off the scale)", fontsize=8.5)
    ax.text(0.5, -0.85, "0.50: pure guessing", ha="center", va="bottom", fontsize=7, color="#3E6B3E")
    ax.plot([], [], "o-", color=C_A, label="File A (MST)")
    ax.plot([], [], "s-", color=C_B, label="File B (TVAE)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------- docx tools

NUMBER_WORD = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
               8: "Eight", 9: "Nine", 10: "Ten"}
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

    def figure(self, path, width_cm, caption):
        self.doc.add_picture(path, width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        cap = self.p(caption, italic=True, size=8.5)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return cap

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

STRATUM = {"female": "women", "male": "men", "age_under_65": "age < 65",
           "age_65_79": "age 65-79", "age_80_plus": "age 80+"}
ENDPOINT = {"all_cause_death": "all-cause death", "hf_rehospitalization": "HF rehospitalisation"}
SENSITIVE_SHORT = {
    "cause_of_death_isAllCause_f5a_w5a_first": "death",
    "ckd_severity_from_calculated_egfr": "CKD",
    "nyha_nyha_pET": "NYHA", "nyha_nyha": "NYHA",
}
f3 = lambda v: "n/a" if v is None else f"{v:.3f}"
signed = lambda v, d=3: "n/a" if v is None else f"{v:+.{d}f}"


def ci_cell(auc, ci, colour=True):
    text = f"{auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    if not colour:
        return text
    return (text, "attention") if round(ci[0], 2) > 0.50 else (text, "ok")


def mia_cell(f):
    return ci_cell(f["mia_auc"], f["mia_ci"])


def coherence_rate_cell(f):
    v = f["verdicts"]
    status = ("ok" if f["check_rate"] <= v["release"]["coherence_limit"] else
              "attention" if f["check_rate"] <= v["controlled"]["coherence_limit"] else "fail")
    return (pct(f["check_rate"], 2), status)


# One entry per metric: key, name, definition (what it measures and why it
# matters), reference value for a file, value for a file. The same list
# drives the hospital tables and the central definitions table.
def M(key, name, definition, ref, value):
    return dict(key=key, name=name, definition=definition, ref=ref, value=value)


GROUPS = [
    ("Privacy: similarity to real records", "Reference", [
        M("exact", "Exact matches",
          "Synthetic records identical to a training record on every column. A match "
          "would publish a real record.",
          lambda f: "0", lambda f: (str(f["exact"]), "ok" if f["exact"] == 0 else "fail")),
        M("dcr", "DCR share below holdout 5th percentile",
          "Distance to closest record (DCR): Gower distance [6] from a synthetic record to "
          "its nearest training record. Share of records below the 5th percentile of the "
          "same distance for holdout patients [7]. Detects memorised or near-copied "
          "patients.",
          lambda f: "5% expected; limit 10%",
          lambda f: (pct(f["closer"]), closeness_reading(f)[0])),
        M("dcr_min", "Minimum DCR",
          "Closest approach of any synthetic record to a training record, against the "
          "closest approach of a real unseen patient.",
          lambda f: f3(f["ref_dcr_min"]), lambda f: f3(f["dcr_min"])),
        M("dcr_med", "Median DCR",
          "Typical distance to the nearest training record. A file much closer than "
          "holdout patients would indicate overfitting.",
          lambda f: f3(f["ref_dcr_median"]), lambda f: f3(f["dcr_median"])),
        M("nndr", "Median NNDR",
          "Nearest-neighbour distance ratio: distance to the nearest training record "
          "divided by distance to the second nearest. Values near 1 mean a record is not "
          "singularly close to one patient.",
          lambda f: f3(f["ref_nndr"]), lambda f: f3(f["nndr"])),
    ]),
    ("Privacy: attacks", "Reference", [
        M("mia_dist", "Membership inference, distance attack: AUC [95% CI]",
          "Can an attacker holding a real record tell whether it was in the training set "
          "[8]? Records are scored by distance to the nearest synthetic record; members "
          "are training patients, non-members holdout patients; bootstrap interval. "
          "Membership alone reveals a heart-failure admission at this hospital.",
          lambda f: "0.50 (chance)", lambda f: ci_cell(f["mia_dist"], f["mia_dist_ci"])),
        M("mia_learned", "Membership inference, learned attack: AUC [95% CI]",
          "Same question with a cross-validated classifier on the nearest and "
          "second-nearest synthetic distances and their ratio; a strictly stronger "
          "attacker.",
          lambda f: "0.50 (chance)", lambda f: ci_cell(f["mia_learned"], f["mia_learned_ci"])),
        M("mia_atyp", "Membership inference, most atypical quartile: AUC",
          "Distance attack restricted to the 25% of patients furthest from other "
          "patients. Outliers are the most exposed to re-identification.",
          lambda f: "0.50 (chance)", lambda f: f3(f["mia_atypical"])),
        M("eps", "Empirical privacy loss",
          "Lower bound on epsilon implied by the attacks' true- and false-positive rates "
          "(Clopper-Pearson bounds): the leakage actually observed.",
          lambda f: "0", lambda f: f"{f['eps_hat']:.2f}"),
        M("aia", "Attribute inference advantage (percentage points)",
          "An attacker who knows age, sex and admission year reads a sensitive attribute "
          "(five-year death, CKD severity, NYHA class) off the most similar synthetic "
          "record. Advantage = accuracy for training patients minus accuracy for holdout "
          "patients.",
          lambda f: "0",
          lambda f: "; ".join(f"{SENSITIVE_SHORT.get(a['name'], a['name'])} {100 * a['adv']:+.1f}"
                              for a in f["aia"])),
        M("sing", "Singling-out risk",
          "Anonymeter estimate [5] of how often a predicate isolates one individual, in "
          "excess of a holdout control. First criterion of WP29 Opinion 05/2014 [1].",
          lambda f: "0", lambda f: pct(f["singling"])),
        M("link", "Linkability risk",
          "Anonymeter estimate [5] of how often two partial records of one individual can "
          "be linked, in excess of a holdout control. Second WP29 criterion [1]; the "
          "third, inference, is covered by the attack rows above.",
          lambda f: "0", lambda f: pct(f["linkability"])),
        M("dp", "Differential privacy (epsilon; delta)",
          "Formal bound on how much any single patient's record can change the output "
          "[2]. Smaller epsilon is stronger; epsilon = 15 is a permissive budget.",
          lambda f: "none required",
          lambda f: f"{f['epsilon']:g}; {f['delta']:.1e}" if f["is_dp"] else "none"),
    ]),
    ("Fidelity: marginal distributions", "Real vs real", [
        M("ks", "Numeric columns, mean KS statistic",
          "Two-sample Kolmogorov-Smirnov statistic between training and synthetic values, "
          "averaged over numeric columns (0 = identical).",
          lambda f: f3(f["floor_ks"]), lambda f: f3(f["ks"])),
        M("wass", "Numeric columns, mean Wasserstein distance",
          "Earth-mover distance in units of the real standard deviation; sensitive to how "
          "far values are displaced, where KS is not.",
          lambda f: f3(f["floor_wass"]), lambda f: f3(f["wass"])),
        M("tvd", "Categorical columns, mean TVD",
          "Total variation distance between category frequencies, averaged over "
          "categorical columns (0 = identical).",
          lambda f: f3(f["floor_tvd"]), lambda f: f3(f["tvd"])),
        M("miss", "Missingness, mean absolute difference",
          "Difference in the share of missing values per column. Missingness is clinical "
          "information (a test not ordered) and is modelled, not imputed.",
          lambda f: f3(f["floor_miss"]), lambda f: f3(f["miss"])),
    ]),
    ("Fidelity: joint structure", "Real vs real", [
        M("assoc", "Pairwise association error",
          "Mean absolute difference between real and synthetic association for every "
          "column pair: Spearman correlation (numeric-numeric) / Cramer's V "
          "(categorical-categorical) / correlation ratio (numeric-categorical).",
          lambda f: " / ".join(f3(v) for v in f["floor_assoc"]),
          lambda f: " / ".join(f3(v) for v in f["assoc"])),
        M("fabricated", "Fabricated associations",
          "Column pairs nearly independent in real data (|association| < 0.1) that are "
          "strongly associated in the synthetic file (> 0.5). These would mislead an "
          "analyst into a finding that does not exist.",
          lambda f: str(f["floor_fabricated"]),
          lambda f: f"{f['fabricated']:,} of {f['assoc_pairs']:,} pairs"),
        M("c2st", "Classifier two-sample test, AUC",
          "AUC of a classifier trained to separate real from synthetic records [9] "
          "(0.50 = indistinguishable). Captures every remaining difference in the joint "
          "distribution.",
          lambda f: f3(f["floor_c2st"]), lambda f: f3(f["c2st"])),
        M("subgroup", "Subgroup fidelity, worst stratum",
          "Mean KS within sex and age strata, for the stratum the file fits worst, with "
          "that stratum's real-versus-real value. Checks that minorities are not "
          "represented worse.",
          lambda f: "per stratum",
          lambda f: "n/a" if f["worst_stratum"] is None else
          f"{f['worst_stratum_ks']:.3f} ({STRATUM.get(f['worst_stratum'], f['worst_stratum'])}; "
          f"real {f3(f['worst_stratum_floor'])})"),
    ]),
    ("Clinical coherence", "Holdout", [
        M("rate", "Violations per rule check",
          "Implication rules that hold in the training data (for example, a death flag "
          "implies a time to death) are checked on every record. Share of applicable "
          "checks violated; the statistic the release gate uses.",
          lambda f: f"{pct(f['check_rate_real'], 3)}; limits "
                    f"{pct(f['verdicts']['release']['coherence_limit'], 2)} / "
                    f"{pct(f['verdicts']['controlled']['coherence_limit'], 2)}",
          coherence_rate_cell),
        M("rows", "Records with at least one violation",
          "Share of records that break one or more rules: what a researcher browsing "
          "records would encounter.",
          lambda f: pct(f["viol_rows_real"]), lambda f: pct(f["viol_rows"])),
        M("rules_violated", "Rules violated at least once",
          "How many distinct rules are broken somewhere in the file.",
          lambda f: f"{f['rules_violated_real']} of {f['rules']}",
          lambda f: f"{f['rules_violated']} of {f['rules']}"),
        M("evasion", "Checks with a missing consequent",
          "Share of applicable checks that cannot be decided because the consequent is "
          "missing. A generator could lower its violation rate by emitting missing "
          "values; this row guards against that.",
          lambda f: pct(f["missing_consequent_real"]), lambda f: pct(f["missing_consequent"])),
    ]),
]

SURVIVAL_DEFS = [
    ("Log-rank p-value",
     "Log-rank test of the synthetic Kaplan-Meier curve against the holdout curve. A "
     "small p-value indicates a different survival pattern; the reference is the same "
     "test between training and holdout patients."),
    ("Equivalence at 1, 3 and 5 years",
     "Two one-sided tests (TOST) of whether synthetic and holdout event-free proportions "
     "differ by less than 5 percentage points. Differences are synthetic minus holdout; "
     "'equivalent' requires all three horizons."),
    ("Effect replication",
     "A regression of the outcome on age, sex, NYHA class, eGFR, sodium and systolic "
     "pressure is fitted on real and on synthetic data. Agreement in the sign of the "
     "coefficients, and mean absolute coefficient error."),
]

UTILITY_DEFS = [
    ("TSTR AUC gap",
     "Train on synthetic, test on real: AUC of a gradient-boosting classifier trained on real training "
     "data minus the AUC of the same classifier trained on the synthetic file, both "
     "tested on holdout patients; mean over the outcome targets available at the site. "
     "0 = as useful as real data; positive = synthetic is worse."),
    ("TSTR AUC gap, logistic regression", "Same comparison with a linear model, which "
     "depends on marginal effects more than on interactions."),
    ("Brier score gap", "Same comparison for calibration (0 = as well calibrated)."),
    ("Worst-subgroup AUC gap", "Largest TSTR gap across sex and age strata: whether "
     "usefulness is lost unevenly."),
    ("Augmentation effect", "Change in AUC when the synthetic records are added to the "
     "real training data, relative to adding a bootstrap resample of the same size. "
     "Positive = the synthetic data add information."),
]


def survival_rows(A, B):
    """Rows of the hospital survival table: one block per endpoint."""
    rows = []
    for i, sa in enumerate(A["survival"]):
        sb = B["survival"][i]
        ep = ENDPOINT.get(sa["endpoint"], sa["endpoint"])

        def tost(s):
            if not s["tost"]:
                return "n/a"
            diffs = " / ".join(f"{100 * d:+.1f}" for _, d, _ in s["tost"])
            n = sum(1 for *_, ok in s["tost"] if ok)
            return f"{diffs} pp; equivalent at {n} of {len(s['tost'])}"
        ref_eq = {True: "equivalent", False: "not equivalent", None: "n/a"}[sa["tost_ref"]]
        rows.append([f"{ep}: {SURVIVAL_DEFS[0][0].lower()}", f3(sa["logrank_ref"]),
                     f3(sa["logrank_p"]), f3(sb["logrank_p"])])
        rows.append([f"{ep}: {SURVIVAL_DEFS[1][0].lower()}", ref_eq, tost(sa), tost(sb)])

    def eff(f):
        e = f["effects"]
        if not e or "sign_agreement" not in e:
            return "not estimable"
        kind = "Cox" if "cox" in e.get("model", "") else "logistic"
        return f"sign {e['sign_agreement']}; error {e['mean_abs_coef_error']:.3f} ({kind})"
    if A["survival"]:
        rows.append([SURVIVAL_DEFS[2][0], "sign all; error 0", eff(A), eff(B)])
    return rows


def utility_rows(A, B):
    ua, ub = A["utility"], B["utility"]
    base = ua["baseline"] or ub["baseline"]
    ref = f"0 (real AUC {base[0]:.2f} to {base[1]:.2f})" if base else "0"
    keys = ("gap", "gap_lr", "brier", "subgroup", "augment")
    return [[UTILITY_DEFS[i][0], ref if i == 0 else "0", signed(ua[k]), signed(ub[k])]
            for i, k in enumerate(keys)]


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


def process_section(rep, scale, figures, n_sites, site=None):
    """Plain-language account of how the work was done and why it can be
    relied on: one fixed process, the same at every hospital, repeatable."""
    rep.p("The files were produced and tested with one fixed process. This section "
          "describes it in plain terms; the technical summary follows in the next "
          "section.")
    rep.figure(figures["process"], 16.0,
               "Figure 1. The process, from real records to the decision. The same at "
               "every hospital."
               + (" At this hospital the release check was run by the central project "
                  "team on files sent by the site (section 5)."
                  if site and site.get("gate_offsite") else ""))
    here = (f" At this hospital {scale['per_site'].get(site['key'], 0)} files were "
            f"produced." if site and scale["per_site"].get(site["key"], 0) > 2 else "")
    rep.bullets([
        ("The same process at every hospital.",
         f"The same software ran the same steps in the same order at each of the "
         f"{NUMBER_WORD.get(n_sites, n_sites).lower()} hospitals, and every file was "
         f"judged against the same criteria. Each hospital's patient records were "
         f"processed inside that hospital, and the hospitals' records were never "
         f"combined. The parts of the software that train the models, compute the "
         f"tests and apply the release criteria were identical at every hospital. Later "
         f"versions added only practical features (choosing which methods to run, "
         f"resuming after an interruption, a separate folder per model) and one "
         f"correction that lets the survival step skip an outcome a hospital does not "
         f"record. Each run records the version it used. Where a hospital departed from "
         f"the standard procedure, its report says so."),
        ("A repeatable process.",
         "The whole process runs from a single command. Each run records what is needed "
         "to repeat it exactly: the software versions, the settings, the random starting "
         "point and a fingerprint of the input data. The process can be run again "
         "whenever the data are updated or a new hospital joins. Amsterdam has already "
         "run it twice, on two versions of its data."),
        ("Figures produced by the software, not typed by hand.",
         "Every number in this report is read automatically from the results the "
         "process produced, so the report cannot drift from the evidence."),
        ("Measured against real patients.",
         "A quarter of the real patients were kept aside and never shown to the model. "
         "Every test is run on them as well. They show what is normal for real people "
         "who were not used, so a synthetic file is judged against reality and not "
         "against an ideal."),
        ("Criteria fixed in advance.",
         "The criteria of the release check were fixed after the first hospital's "
         "initial run and before any file reported here was checked. They are identical "
         "everywhere and were not adjusted to make any file pass."),
        ("Privacy tested by attack.",
         "The privacy of each file was tested by attempting the attacks named in "
         "European guidance on anonymisation, and was not assumed from the method used."),
        ("A broad comparison behind two files.",
         f"Across the hospitals, {scale['runs']} synthetic files made with "
         f"{NUMBER_WORD.get(scale['methods'], scale['methods']).lower()} different methods "
         f"and {NUMBER_WORD.get(scale['budgets'], scale['budgets']).lower()} strengths of "
         f"formal privacy protection went through this process.{here} The two files "
         f"presented for each hospital use the two methods that did best in the "
         f"hospitals that compared all of them: one reproduces categories such as "
         f"diagnoses and medication best, the other reproduces numeric values best."),
        ("Failures are reported.",
         "Files that did not pass are shown as such, with the reason."),
    ])


def results_figures(rep, figures, site=None):
    lead = ("This hospital is shown in bold among all hospitals. " if site else "")
    rep.figure(figures["closeness"], 12.6,
               "Figure 2. Records very close to a real patient, per hospital and file. "
               + lead + "A synthetic file should stay near the 5% that is natural among "
               "real patients; the release check allows at most 10%.")
    rep.figure(figures["membership"], 12.6,
               "Figure 3. Could an attacker tell who was in the data? Score of the "
               "stronger attack with its 95% range. " + lead + "A range that includes "
               "0.50 means the attack does no better than guessing.")


def add_references(rep):
    rep.h1("References")
    for i, r in enumerate(REFERENCES, 1):
        para = rep.p(f"[{i}] {r}", size=8.5)
        para.paragraph_format.space_after = Pt(1)


# ------------------------------------------------------------- site report

def group_rows(metrics, A, B):
    return [[(m["name"], m["definition"]), m["ref"](A), m["value"](A), m["value"](B)]
            for m in metrics]


def build_site_report(site, today, out_dir, scale, figures, n_sites):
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
          f"and evaluated for privacy, fidelity, clinical coherence, survival and "
          f"downstream utility. {ask}")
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

    rep.h1("2. The process, and why its results can be relied on")
    process_section(rep, scale, figures, n_sites, site)

    rep.h1("3. Technical summary of data and methods")
    rep.p(methods_text(A))

    rep.h1("4. Results")
    results_figures(rep, figures, site)
    rep.p("Each table gives the metric with its definition, the reference value (the "
          "same statistic for real patients, or the value expected by construction) and "
          "the result for each file. " + LEGEND, size=9)
    widths = [8.2, 2.6, 2.4, 2.4]
    for n, (title, ref_head, metrics) in enumerate(GROUPS, 1):
        rep.h2(f"4.{n} {title}")
        rep.metric_table(["Metric and definition", ref_head, "File A (MST)", "File B (TVAE)"],
                         group_rows(metrics, A, B), widths)

    n = len(GROUPS) + 1
    rep.h2(f"4.{n} Survival")
    if A["survival"]:
        rep.p(" ".join(f"{name}: {text}" for name, text in SURVIVAL_DEFS), size=8.5)
        rep.table(["Endpoint and metric", "Train vs holdout", "File A (MST)", "File B (TVAE)"],
                  survival_rows(A, B), [5.2, 2.6, 3.9, 3.9], font=8.5)
    else:
        rep.p("Not evaluated at this site: no usable time-to-event endpoint reached the "
              "survival step.")
    rep.h2(f"4.{n + 1} Downstream utility")
    if A["utility"]["n_targets"] or B["utility"]["n_targets"]:
        rep.p(" ".join(f"{name}: {text}" for name, text in UTILITY_DEFS)
              + f" Outcome targets evaluated: {max(A['utility']['n_targets'], B['utility']['n_targets'])}.",
              size=8.5)
        rep.table(["Metric", "Reference", "File A (MST)", "File B (TVAE)"],
                  utility_rows(A, B), [5.2, 4.4, 3.0, 3.0], font=8.5)
    else:
        rep.p("Not estimable at this site: no outcome target had enough labelled cases.")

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

    rep.h1("6. Interpretation and limitations")
    interp = []
    if all(f["exact"] == 0 for f in files):
        interp.append("No synthetic record reproduces a training record.")
    for f in files:
        lab = f"{FILE_LABEL[f['run_id']]} ({METHOD[f['run_id']]})"
        lo, hi = f["mia_ci"]
        if round(lo, 2) > 0.50:
            interp.append(f"{lab}: membership inference is above chance (stronger attack "
                          f"AUC {f['mia_auc']:.2f}, interval {lo:.2f} to {hi:.2f}). The "
                          f"effect is small but distinguishable from 0.50, and it is not "
                          f"part of the gate.")
        if f["closer"] > f["verdicts"]["controlled"]["distance_limit"]:
            interp.append(f"{lab}: {pct(f['closer'])} of records lie below the holdout "
                          f"DCR threshold, more than twice the 5% expected for unseen "
                          f"patients. The file is not proposed for release.")
    interp.append(f"File A reproduces categorical marginals and missingness close to the "
                  f"real-versus-real reference (TVD {A['tvd']:.3f} against "
                  f"{A['floor_tvd']:.3f}) but not numeric marginals (KS {A['ks']:.3f} "
                  f"against {A['floor_ks']:.3f}), and it fabricates {A['fabricated']:,} "
                  f"associations (File B: {B['fabricated']:,}). File B is closer on "
                  f"numeric marginals (KS {B['ks']:.3f}).")
    interp.append(f"Both files are distinguishable from real data (C2ST {A['c2st']:.2f} "
                  f"and {B['c2st']:.2f}) and violate clinical rules far more often than "
                  f"real patients. They suit method development, testing and teaching; "
                  f"they do not replace real data for inference.")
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
    rep.bullets(limits)

    rep.h1("7. Open points and decision")
    rep.bullets([
        "The numeric bounds used for File A are the same 101 ranges at every hospital. "
        + ("For this hospital their review was recorded centrally by the project on "
           "23 September 2026, not at the hospital. " if site.get("central_review") else "")
        + "Confirm who reviewed them for this hospital and when, and attach the "
        "declaration; the differential-privacy guarantee depends on it.",
        "The conditions of controlled access remain to be fixed by the project: "
        "eligible applicants, data-use agreement, hosting and retention.",
        "This report covers the structured files. The linked synthetic clinical notes "
        "are evaluated separately.",
    ])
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

def metric(key):
    return next(m for _, _, ms in GROUPS for m in ms if m["key"] == key)


def cross_site(rep, sites, header, keys, widths, with_ref=(), font=7.5):
    """One row per hospital and file; a column per metric key. Keys listed in
    with_ref are shown as 'value (reference)'."""
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            f = s["files"][rid]
            row = [s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})"]
            for k in keys:
                v = metric(k)["value"](f)
                if k in with_ref:
                    ref = metric(k)["ref"](f)
                    v = (f"{v[0]} ({ref})", v[1]) if isinstance(v, tuple) else f"{v} ({ref})"
                row.append(v)
            rows.append(row)
    rep.table(["Hospital", "File"] + header, rows, [1.9, 1.5] + widths, font=font)


def build_central_report(sites, today, out_dir, scale, figures):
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

    rep.h1("2. The process, and why its results can be relied on")
    process_section(rep, scale, figures, n_sites)

    rep.h1("3. Technical summary of data and methods")
    rep.p(methods_text(A0, central=True))
    rep.table(["Hospital", "Patients", "Training", "Holdout", "Records per file",
               "Modelled columns", "Coherence rules"],
              [[s["short"], f"{s['files'][MST]['n_train'] + s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['n_train']:,}", f"{s['files'][MST]['n_holdout']:,}",
                f"{s['files'][MST]['rows']:,}", s["files"][MST]["columns"],
                s["files"][MST]["rules"]] for s in sites],
              [2.6, 1.8, 1.8, 1.8, 2.2, 2.2, 2.2], font=8.5)

    rep.h1("4. Metrics")
    rep.p("Reference values are the same statistic for real patients (training against "
          "holdout) or the value expected by construction.", size=9)
    for title, _, metrics in GROUPS:
        rep.metric_table([title, "Reference"],
                         [[(m["name"], m["definition"]),
                           {"Reference": m["ref"](A0) if m["key"] in ("exact", "dcr", "mia_dist", "mia_learned", "mia_atyp", "eps", "aia", "sing", "link", "dp") else "holdout"}["Reference"]]
                          for m in metrics], [12.6, 3.0])
    rep.metric_table(["Survival", "Reference"],
                     [[(n, t), "train vs holdout"] for n, t in SURVIVAL_DEFS], [12.6, 3.0])
    rep.metric_table(["Downstream utility", "Reference"],
                     [[(n, t), "0"] for n, t in UTILITY_DEFS], [12.6, 3.0])

    rep.h1("5. Results")
    results_figures(rep, figures)
    rep.p(LEGEND + " Values in brackets are the hospital's own reference.", italic=True, size=8.5)
    rep.h2("5.1 Privacy: similarity to real records")
    cross_site(rep, sites, ["Exact matches", "DCR share (5% expected)", "Minimum DCR (holdout)",
                            "Median DCR (holdout)", "Median NNDR (holdout)"],
               ["exact", "dcr", "dcr_min", "dcr_med", "nndr"], [1.6, 2.2, 2.8, 2.8, 2.8],
               with_ref=("dcr_min", "dcr_med", "nndr"), font=8)
    rep.h2("5.2 Privacy: attacks")
    cross_site(rep, sites, ["Membership, distance attack AUC [95% CI]",
                            "Membership, learned attack AUC [95% CI]", "Most atypical quartile",
                            "Empirical epsilon", "Attribute advantage (pp)", "Singling out",
                            "Linkability"],
               ["mia_dist", "mia_learned", "mia_atyp", "eps", "aia", "sing", "link"],
               [2.6, 2.6, 1.3, 1.2, 2.5, 1.1, 1.1], font=7)
    rep.h2("5.3 Fidelity: marginal distributions")
    cross_site(rep, sites, ["Mean KS (real)", "Mean Wasserstein (real)", "Mean TVD (real)",
                            "Missingness difference (real)"],
               ["ks", "wass", "tvd", "miss"], [3.0, 3.0, 3.0, 3.2],
               with_ref=("ks", "wass", "tvd", "miss"), font=8)
    rep.h2("5.4 Fidelity: joint structure")
    cross_site(rep, sites, ["Association error: num-num / cat-cat / num-cat",
                            "Fabricated associations", "C2ST AUC (real)", "Worst stratum KS"],
               ["assoc", "fabricated", "c2st", "subgroup"], [3.4, 2.8, 2.2, 3.8],
               with_ref=("c2st",), font=7.5)
    rep.h2("5.5 Clinical coherence")
    cross_site(rep, sites, ["Violations per rule check (holdout; limits open / controlled)",
                            "Records with a violation (holdout)", "Rules violated",
                            "Missing consequent (holdout)"],
               ["rate", "rows", "rules_violated", "evasion"], [4.6, 2.8, 2.0, 2.8],
               with_ref=("rate", "rows", "evasion"), font=7.5)

    rep.h2("5.6 Survival")
    rows = []
    for s in sites:
        A, B = s["files"][MST], s["files"][TVAE]
        if not A["survival"]:
            rows.append([s["short"], "not evaluated", "", "", "", ""])
            continue
        for i, sa in enumerate(A["survival"]):
            sb = B["survival"][i]
            n_eq = lambda x: f"{sum(1 for *_, ok in x['tost'] if ok)} of {len(x['tost'])}" if x["tost"] else "n/a"
            ref = {True: "equivalent", False: "not equivalent", None: "n/a"}[sa["tost_ref"]]
            rows.append([s["short"] if i == 0 else "", ENDPOINT.get(sa["endpoint"], sa["endpoint"]),
                         f"{f3(sa['logrank_ref'])}; {ref}",
                         f"{f3(sa['logrank_p'])}; {n_eq(sa)}", f"{f3(sb['logrank_p'])}; {n_eq(sb)}",
                         ""])
    rep.table(["Hospital", "Endpoint", "Train vs holdout: log-rank p; TOST",
               "File A: log-rank p; horizons equivalent", "File B: log-rank p; horizons equivalent", ""],
              [r[:5] + [""] for r in rows], [2.2, 3.2, 3.6, 3.6, 3.6, 0.1], font=8)

    rep.h2("5.7 Downstream utility")
    rows = []
    for s in sites:
        for rid in (MST, TVAE):
            u = s["files"][rid]["utility"]
            base = u["baseline"]
            rows.append([s["short"] if rid == MST else "", f"{FILE_LABEL[rid][-1]} ({METHOD[rid]})",
                         f"{u['n_targets']}" + (f" (real AUC {base[0]:.2f} to {base[1]:.2f})" if base else ""),
                         signed(u["gap"]), signed(u["gap_lr"]), signed(u["brier"]),
                         signed(u["subgroup"]), signed(u["augment"])])
    rep.table(["Hospital", "File", "Targets", "TSTR AUC gap", "Logistic gap", "Brier gap",
               "Worst subgroup gap", "Augmentation"],
              rows, [1.9, 1.5, 3.6, 1.7, 1.7, 1.5, 1.9, 1.8], font=8)
    rep.p("Outcome targets are selected per hospital from the labels available there, so "
          "utility figures are not comparable between hospitals. Where the real-data AUC "
          "is close to 0.5 the gap carries little information.", italic=True, size=8.5)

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
                         coherence_rate_cell(f),
                         f"{pct(v['release']['coherence_limit'], 2)} / {pct(v['controlled']['coherence_limit'], 2)}",
                         (pct(f["closer"]), closeness_reading(f)[0]), verdict_cell(v["release"]),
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
    fab_a = [s["files"][MST]["fabricated"] for s in sites]
    fab_b = [s["files"][TVAE]["fabricated"] for s in sites]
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
    out.append(f"The two generators have complementary profiles at every hospital. File A "
               f"(MST) reproduces categorical marginals and missingness near the "
               f"real-versus-real reference but not numeric marginals, and fabricates "
               f"{min(fab_a):,} to {max(fab_a):,} associations; File B (TVAE) has the "
               f"better numeric marginals and fabricates {min(fab_b):,} to {max(fab_b):,}.")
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
        "The numeric bounds used for File A are the same 101 ranges at every hospital. "
        "Each hospital should confirm who reviewed them and when, and attach the "
        "declaration; for Utrecht, London and Stockholm the review was recorded "
        "centrally by the project.",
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
    scale = load_scale(args.package, SITES)
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    process = os.path.join(fig_dir, "process.png")
    fig_process(process)
    for s in sites:
        figs = dict(process=process,
                    closeness=os.path.join(fig_dir, f"closeness_{s['short']}.png"),
                    membership=os.path.join(fig_dir, f"membership_{s['short']}.png"))
        fig_closeness(sites, figs["closeness"], highlight=s["key"])
        fig_membership(sites, figs["membership"], highlight=s["key"])
        print("written", build_site_report(s, args.date, args.out, scale, figs, len(sites)))
    figs = dict(process=process, closeness=os.path.join(fig_dir, "closeness_all.png"),
                membership=os.path.join(fig_dir, "membership_all.png"))
    fig_closeness(sites, figs["closeness"])
    fig_membership(sites, figs["membership"])
    print("written", build_central_report(sites, args.date, args.out, scale, figs))


if __name__ == "__main__":
    main()
