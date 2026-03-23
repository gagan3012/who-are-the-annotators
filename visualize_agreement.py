# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "matplotlib>=3.8",
#     "seaborn>=0.13",
#     "numpy>=1.26",
# ]
# ///
"""
Visualise LLM-vs-Human agreement from the batch annotation pipeline.

Usage:
    uv run visualize_agreement.py

Produces individual PNGs + a combined dashboard in agreement_visualizations/.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns

# ── paths ────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent / "Processed_PDFs"
GPT41_DIR = BASE / "Combined_Agreement_batch_gpt-4.1-global-batch"
GPT5_DIR = BASE / "Combined_Agreement_batch_gpt-5-batch"
OUT_DIR = Path(__file__).resolve().parent / "agreement_visualizations"
OUT_DIR.mkdir(exist_ok=True)

# ── style ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.05)
PALETTE = sns.color_palette("colorblind")
C_GPT41, C_GPT5, C_ACCENT = PALETTE[0], PALETTE[1], PALETTE[2]

BG     = "#f8f9fa"
C_GOOD = "#2ecc71"
C_OK   = "#f39c12"
C_BAD  = "#e74c3c"

# ── field semantic groups ────────────────────────────────────────────────
FIELD_GROUPS = {
    "Task & Data": [
        "nlp_task_type", "guidelines_released",
        "iaa_metric_name", "iaa_value",
    ],
    "Annotator Count": [
        "annotators_per_item", "total_annotators",
        "total_annotated_items", "items_per_annotator",
    ],
    "Process & Quality": [
        "recruitment", "crowd_qualifications_screening",
        "annotator_training", "quality_control_filtering",
        "disagreement_resolution_adjudication",
    ],
    "Demographics": [
        "language_proficiency", "expertise_level",
        "age_reported", "gender_reported",
        "nation_origin_reported", "nation_residence_reported",
        "education_reported", "political_orientation_reported",
    ],
    "Compensation": [
        "payment_currency", "compensation",
    ],
}

FIELD_LABELS = {
    "nlp_task_type": "NLP Task Type",
    "guidelines_released": "Guidelines Released",
    "iaa_metric_name": "IAA Metric Name",
    "iaa_value": "IAA Value",
    "annotators_per_item": "Annotators / Item",
    "total_annotators": "Total Annotators",
    "total_annotated_items": "Total Items",
    "items_per_annotator": "Items / Annotator",
    "recruitment": "Recruitment",
    "crowd_qualifications_screening": "Crowd Screening",
    "annotator_training": "Training",
    "language_proficiency": "Language Proficiency",
    "expertise_level": "Expertise Level",
    "payment_currency": "Payment Currency",
    "compensation": "Compensation",
    "age_reported": "Age Reported",
    "gender_reported": "Gender Reported",
    "nation_origin_reported": "Nation Origin",
    "nation_residence_reported": "Nation Residence",
    "education_reported": "Education",
    "political_orientation_reported": "Political Orient.",
    "quality_control_filtering": "Quality Filtering",
    "disagreement_resolution_adjudication": "Disagreement Res.",
}


# ── helpers ──────────────────────────────────────────────────────────────
def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_per_file(directory: Path) -> list[dict]:
    """Load all individual *_agreement.json files."""
    records = []
    for p in sorted(directory.glob("*_agreement.json")):
        if p.name == "agreement_summary.json":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        m = re.match(r"(.+)-(\w+)_agreement\.json", p.name)
        if m:
            data["_paper"] = m.group(1)
            data["_annotator"] = m.group(2)
        records.append(data)
    return records


def per_field_match(record: dict) -> dict[str, bool]:
    """Compare llm vs human for every extraction field in a single record."""
    results = {}
    for st in record.get("aligned_subtasks", []):
        llm = st.get("llm", {})
        human = st.get("human", {})
        for field in FIELD_LABELS:
            lv = llm.get(field)
            hv = human.get(field)
            if lv is not None and hv is not None:
                if isinstance(lv, list):
                    lv = tuple(sorted(str(x).strip().lower() for x in lv))
                else:
                    lv = str(lv).strip().lower()
                if isinstance(hv, list):
                    hv = tuple(sorted(str(x).strip().lower() for x in hv))
                else:
                    hv = str(hv).strip().lower()
                results[field] = lv == hv
    return results


def pretty(field: str) -> str:
    return FIELD_LABELS.get(field, field.replace("_", " ").title())


def rate_color(rate: float) -> str:
    if rate >= 0.9:
        return C_GOOD
    if rate >= 0.7:
        return C_OK
    return C_BAD


def _save(fig, name: str):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png")


# ── load data ────────────────────────────────────────────────────────────
print("Loading data ...")
summary_41 = load_summary(GPT41_DIR / "agreement_summary.json")
summary_5 = load_summary(GPT5_DIR / "agreement_summary.json")
records_41 = load_per_file(GPT41_DIR)
records_5 = load_per_file(GPT5_DIR)

all_fields = list(FIELD_LABELS.keys())

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 1 : Field-level agreement  (GPT-4.1 vs GPT-5 side-by-side)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 1 - Model comparison ...")
fig, ax = plt.subplots(figsize=(11, 8))
y = np.arange(len(all_fields))
bar_h = 0.35

rates_41 = [summary_41["field_agreement"].get(f, {}).get("rate", 0) for f in all_fields]
rates_5 = [summary_5["field_agreement"].get(f, {}).get("rate", 0) for f in all_fields]

bars1 = ax.barh(y + bar_h / 2, rates_41, bar_h, label="GPT-4.1", color=C_GPT41, edgecolor="white")
bars2 = ax.barh(y - bar_h / 2, rates_5, bar_h, label="GPT-5", color=C_GPT5, edgecolor="white")

for bar_set in (bars1, bars2):
    for bar in bar_set:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{w:.0%}", va="center", fontsize=8)

ax.set_yticks(y)
ax.set_yticklabels([pretty(f) for f in all_fields])
ax.set_xlim(0, 1.12)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Agreement Rate")
ax.set_title("LLM <-> Human Agreement by Extraction Field\n(GPT-4.1 vs GPT-5)",
             fontweight="bold")
ax.legend(loc="lower right", frameon=True)
ax.invert_yaxis()
fig.tight_layout()
_save(fig, "01_model_comparison")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 2 : Agreement grouped by field category  (GPT-4.1)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 2 - Category breakdown ...")
cat_rates: dict[str, float] = {}
for cat, fields in FIELD_GROUPS.items():
    matches = sum(summary_41["field_agreement"].get(f, {}).get("matches", 0) for f in fields)
    totals = sum(summary_41["field_agreement"].get(f, {}).get("total", 0) for f in fields)
    cat_rates[cat] = matches / totals if totals else 0

fig, ax = plt.subplots(figsize=(8, 5))
cats = list(cat_rates.keys())
vals = [cat_rates[c] for c in cats]
colors = sns.color_palette("Set2", len(cats))
bars = ax.barh(cats, vals, color=colors, edgecolor="white", height=0.55)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{w:.1%}", va="center", fontsize=10, fontweight="bold")
ax.set_xlim(0, 1.1)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Agreement Rate")
ax.set_title("GPT-4.1 Agreement by Field Category", fontweight="bold")
ax.invert_yaxis()
fig.tight_layout()
_save(fig, "02_category_breakdown")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 3 : Heatmap: field x annotator  (GPT-4.1)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 3 - Annotator x field heatmap ...")
annotators_set = sorted({r["_annotator"] for r in records_41})
heat = np.full((len(all_fields), len(annotators_set)), np.nan)
counts = np.zeros_like(heat)

for rec in records_41:
    ai = annotators_set.index(rec["_annotator"])
    matches = per_field_match(rec)
    for fi, f in enumerate(all_fields):
        if f in matches:
            if np.isnan(heat[fi, ai]):
                heat[fi, ai] = 0.0
                counts[fi, ai] = 0
            heat[fi, ai] += int(matches[f])
            counts[fi, ai] += 1

with np.errstate(divide="ignore", invalid="ignore"):
    heat_rate = np.where(counts > 0, heat / counts, np.nan)

fig, ax = plt.subplots(figsize=(10, 9))
mask = np.isnan(heat_rate)
sns.heatmap(heat_rate, mask=mask, annot=True, fmt=".0%",
            xticklabels=annotators_set,
            yticklabels=[pretty(f) for f in all_fields],
            cmap="RdYlGn", vmin=0, vmax=1,
            linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Agreement rate",
                      "format": mtick.PercentFormatter(1.0)},
            ax=ax)
ax.set_title("Per-Annotator Agreement Heatmap  (GPT-4.1)", fontweight="bold")
ax.set_xlabel("Human Annotator")
fig.tight_layout()
_save(fig, "03_annotator_heatmap")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 4 : Per-paper overall agreement  (GPT-4.1)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 4 - Per-paper agreement ...")
paper_stats: dict[str, dict] = {}
for rec in records_41:
    pid = rec["_paper"]
    matches = per_field_match(rec)
    entry = paper_stats.setdefault(pid, {"match": 0, "total": 0, "annotators": []})
    entry["match"] += sum(matches.values())
    entry["total"] += len(matches)
    entry["annotators"].append(rec["_annotator"])

paper_ids = sorted(paper_stats,
                   key=lambda p: paper_stats[p]["match"] / max(paper_stats[p]["total"], 1))
paper_rates = [paper_stats[p]["match"] / paper_stats[p]["total"] for p in paper_ids]
paper_labels = [f"{p}  ({', '.join(paper_stats[p]['annotators'])})" for p in paper_ids]

fig, ax = plt.subplots(figsize=(10, 7))
colors_paper = [sns.color_palette("coolwarm_r", as_cmap=True)(r) for r in paper_rates]
ax.barh(range(len(paper_ids)), paper_rates, color=colors_paper, edgecolor="white")
ax.set_yticks(range(len(paper_ids)))
ax.set_yticklabels(paper_labels, fontsize=8)
for i, v in enumerate(paper_rates):
    ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8)
ax.set_xlim(0, 1.12)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Overall Agreement Rate")
ax.set_title("Per-Paper LLM <-> Human Agreement  (GPT-4.1)\n(annotators in parentheses)",
             fontweight="bold")
fig.tight_layout()
_save(fig, "04_per_paper")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 5 : Per-annotator overall agreement  (GPT-4.1)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 5 - Per-annotator summary ...")
ann_stats: dict[str, dict] = {}
for rec in records_41:
    a = rec["_annotator"]
    matches = per_field_match(rec)
    entry = ann_stats.setdefault(a, {"match": 0, "total": 0, "papers": 0})
    entry["match"] += sum(matches.values())
    entry["total"] += len(matches)
    entry["papers"] += 1

ann_sorted = sorted(ann_stats,
                    key=lambda a: ann_stats[a]["match"] / max(ann_stats[a]["total"], 1))
ann_rates = [ann_stats[a]["match"] / ann_stats[a]["total"] for a in ann_sorted]
ann_labels = [f"{a}  ({ann_stats[a]['papers']} papers)" for a in ann_sorted]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(ann_labels, ann_rates,
               color=sns.color_palette("viridis", len(ann_sorted)), edgecolor="white")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{w:.1%}", va="center", fontsize=10, fontweight="bold")
ax.set_xlim(0, 1.12)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Agreement Rate")
ax.set_title("Per-Annotator Overall Agreement  (GPT-4.1)", fontweight="bold")
fig.tight_layout()
_save(fig, "05_per_annotator")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 6 : Match confidence distribution  (GPT-4.1)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 6 - Match confidence ...")
conf_counts: dict[str, int] = {}
for rec in records_41:
    for st in rec.get("aligned_subtasks", []):
        c = st.get("match_confidence", "unknown")
        conf_counts[c] = conf_counts.get(c, 0) + 1

fig, ax = plt.subplots(figsize=(6, 4))
labels_c = list(conf_counts.keys())
sizes = list(conf_counts.values())
colors_c = sns.color_palette("pastel", len(labels_c))
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels_c, autopct="%1.0f%%", startangle=140,
    colors=colors_c, textprops={"fontsize": 11})
for at in autotexts:
    at.set_fontweight("bold")
ax.set_title("Subtask Match Confidence Distribution  (GPT-4.1)", fontweight="bold")
fig.tight_layout()
_save(fig, "06_match_confidence")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 7 : Radar: GPT-4.1 vs GPT-5 by category
# ═════════════════════════════════════════════════════════════════════════
print("Figure 7 - Radar comparison ...")
cat_rates_5: dict[str, float] = {}
for cat, fields in FIELD_GROUPS.items():
    matches = sum(summary_5["field_agreement"].get(f, {}).get("matches", 0) for f in fields)
    totals = sum(summary_5["field_agreement"].get(f, {}).get("total", 0) for f in fields)
    cat_rates_5[cat] = matches / totals if totals else 0

categories = list(FIELD_GROUPS.keys())
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

vals_41 = [cat_rates[c] for c in categories] + [cat_rates[categories[0]]]
vals_5r = [cat_rates_5[c] for c in categories] + [cat_rates_5[categories[0]]]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
ax.plot(angles, vals_41, "o-", linewidth=2, label="GPT-4.1", color=C_GPT41)
ax.fill(angles, vals_41, alpha=0.15, color=C_GPT41)
ax.plot(angles, vals_5r, "s-", linewidth=2, label="GPT-5", color=C_GPT5)
ax.fill(angles, vals_5r, alpha=0.15, color=C_GPT5)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("Category-Level Agreement Radar\nGPT-4.1 vs GPT-5",
             fontweight="bold", pad=20)
ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.05))
fig.tight_layout()
_save(fig, "07_radar_comparison")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 8 : Delta chart: where does GPT-5 beat / lose to GPT-4.1?
# ═════════════════════════════════════════════════════════════════════════
print("Figure 8 - Delta chart ...")
deltas = [rates_5[i] - rates_41[i] for i in range(len(all_fields))]
sort_idx = np.argsort(deltas)
sorted_fields = [all_fields[i] for i in sort_idx]
sorted_deltas = [deltas[i] for i in sort_idx]

fig, ax = plt.subplots(figsize=(9, 8))
colors_d = [C_GPT5 if d >= 0 else C_GPT41 for d in sorted_deltas]
ax.barh([pretty(f) for f in sorted_fields], sorted_deltas,
        color=colors_d, edgecolor="white")
ax.axvline(0, color="grey", linewidth=0.8)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Delta Agreement  (GPT-5 - GPT-4.1)")
ax.set_title("Where GPT-5 Improves / Regresses vs GPT-4.1", fontweight="bold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_GPT5, label="GPT-5 better"),
                    Patch(color=C_GPT41, label="GPT-4.1 better")],
          loc="lower right")
fig.tight_layout()
_save(fig, "08_delta_gpt5_vs_gpt41")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 9 : Field difficulty scatter
# ═════════════════════════════════════════════════════════════════════════
print("Figure 9 - Field difficulty scatter ...")
fig, ax = plt.subplots(figsize=(8, 8))
for i, f in enumerate(all_fields):
    ax.scatter(rates_41[i], rates_5[i], s=100, zorder=3, color=C_ACCENT,
               edgecolors="black", linewidth=0.5)
    ax.annotate(pretty(f), (rates_41[i], rates_5[i]),
                textcoords="offset points", xytext=(6, 4), fontsize=7.5)

ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.8, label="Parity line")
ax.set_xlabel("GPT-4.1 Agreement Rate")
ax.set_ylabel("GPT-5 Agreement Rate")
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlim(0.38, 1.05)
ax.set_ylim(0.38, 1.05)
ax.set_title("Field Difficulty Landscape - GPT-4.1 vs GPT-5", fontweight="bold")
ax.legend()
fig.tight_layout()
_save(fig, "09_field_difficulty_scatter")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 10 : Summary dashboard card
# ═════════════════════════════════════════════════════════════════════════
print("Figure 10 - Summary dashboard ...")
fig = plt.figure(figsize=(12, 5))

stats_text = (
    f"Papers analysed:  {len(set(r['_paper'] for r in records_41))}\n"
    f"Annotators:       {len(annotators_set)}\n"
    f"Annotation pairs: {summary_41['total_pairs']}\n"
    f"\n"
    f"GPT-4.1  overall agreement:  {summary_41['overall_rate']:.1%}  "
    f"({summary_41['overall_matches']}/{summary_41['overall_total']})\n"
    f"GPT-5    overall agreement:  {summary_5['overall_rate']:.1%}  "
    f"({summary_5['overall_matches']}/{summary_5['overall_total']})\n"
)

# Identify best/worst fields for GPT-4.1
sorted_fa = sorted(summary_41["field_agreement"].items(), key=lambda x: x[1]["rate"])
worst_f = pretty(sorted_fa[0][0])
worst_r = sorted_fa[0][1]["rate"]
best_f = pretty(sorted_fa[-1][0])
best_r = sorted_fa[-1][1]["rate"]
stats_text += (
    f"\nBest field  (GPT-4.1):  {best_f}  ({best_r:.0%})\n"
    f"Worst field (GPT-4.1):  {worst_f}  ({worst_r:.0%})\n"
)

ax1 = fig.add_axes([0.03, 0.05, 0.45, 0.85])
ax1.axis("off")
ax1.text(0, 1, "Project Summary", transform=ax1.transAxes,
         fontsize=16, fontweight="bold", va="top")
ax1.text(0, 0.85, stats_text, transform=ax1.transAxes,
         fontsize=11, va="top", family="monospace",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f4f8", edgecolor="#ccc"))

ax2 = fig.add_axes([0.55, 0.15, 0.4, 0.7])
models = ["GPT-4.1", "GPT-5"]
overall = [summary_41["overall_rate"], summary_5["overall_rate"]]
bars = ax2.bar(models, overall, color=[C_GPT41, C_GPT5], edgecolor="white", width=0.5)
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
             f"{h:.1%}", ha="center", fontweight="bold", fontsize=14)
ax2.set_ylim(0, 1)
ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax2.set_title("Overall Agreement", fontweight="bold")
ax2.set_ylabel("Agreement Rate")

fig.suptitle("Who Are the Annotators? - LLM Extraction Agreement Dashboard",
             fontsize=14, fontweight="bold", y=0.99)
_save(fig, "10_summary_dashboard")

# ── Console summary table ───────────────────────────────────────────────
print()
print("=" * 72)
print(f"{'Field':<30} {'GPT-4.1':>10} {'GPT-5':>10} {'Delta':>10}")
print("-" * 72)
for i, f in enumerate(all_fields):
    label = pretty(f)
    d = rates_5[i] - rates_41[i]
    sign = "+" if d > 0 else ""
    print(f"{label:<30} {rates_41[i]:>10.1%} {rates_5[i]:>10.1%} {sign}{d:>9.1%}")
print("=" * 72)
print(f"{'OVERALL':<30} {summary_41['overall_rate']:>10.1%} "
      f"{summary_5['overall_rate']:>10.1%} "
      f"{'+' if summary_5['overall_rate'] >= summary_41['overall_rate'] else ''}"
      f"{summary_5['overall_rate'] - summary_41['overall_rate']:>9.1%}")
print()

# ═════════════════════════════════════════════════════════════════════════
# ───────── INSIGHT CHARTS: human annotation landscape ─────────────────
# ═════════════════════════════════════════════════════════════════════════

# ── Helper: extract all human-side values across all records ─────────
def collect_human_values(records: list[dict], field: str) -> list[str]:
    """Return all human-annotation values for a given field."""
    vals = []
    for rec in records:
        for st in rec.get("aligned_subtasks", []):
            hv = st.get("human", {}).get(field)
            if hv is not None:
                if isinstance(hv, list):
                    vals.extend([str(x).strip() for x in hv])
                else:
                    vals.append(str(hv).strip())
    return vals


def collect_llm_values(records: list[dict], field: str) -> list[str]:
    vals = []
    for rec in records:
        for st in rec.get("aligned_subtasks", []):
            lv = st.get("llm", {}).get(field)
            if lv is not None:
                if isinstance(lv, list):
                    vals.extend([str(x).strip() for x in lv])
                else:
                    vals.append(str(lv).strip())
    return vals


# ═════════════════════════════════════════════════════════════════════════
# FIGURE 11 : What NLP task types do the papers study?
# ═════════════════════════════════════════════════════════════════════════
print("Figure 11 - NLP task type distribution ...")
task_types = collect_human_values(records_41, "nlp_task_type")
task_counts: dict[str, int] = {}
for t in task_types:
    task_counts[t] = task_counts.get(t, 0) + 1

fig, ax = plt.subplots(figsize=(8, 5))
labels_t = sorted(task_counts, key=task_counts.get, reverse=True)
vals_t = [task_counts[l] for l in labels_t]
# wrap long labels
labels_t_wrap = [l.replace(" or ", "\nor ").replace(" / ", "\n/ ") for l in labels_t]
colors_t = sns.color_palette("Set2", len(labels_t))
bars = ax.barh(labels_t_wrap, vals_t, color=colors_t, edgecolor="white")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2,
            str(int(w)), va="center", fontsize=10, fontweight="bold")
ax.set_xlabel("Number of Annotation Pairs")
ax.set_title("NLP Task Types Across Papers\n(from human annotations)", fontweight="bold")
ax.invert_yaxis()
fig.tight_layout()
_save(fig, "11_task_type_distribution")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 12 : Recruitment methods
# ═════════════════════════════════════════════════════════════════════════
print("Figure 12 - Recruitment methods ...")
recruit_vals = collect_human_values(records_41, "recruitment")
recruit_counts: dict[str, int] = {}
for r in recruit_vals:
    recruit_counts[r] = recruit_counts.get(r, 0) + 1

fig, ax = plt.subplots(figsize=(7, 5))
labels_r = sorted(recruit_counts, key=recruit_counts.get, reverse=True)
vals_r = [recruit_counts[l] for l in labels_r]
wedges, texts, autotexts = ax.pie(
    vals_r, labels=[l.replace("Recruiting n", "N").replace("crowdsourcing ", "CS\n")
                    for l in labels_r],
    autopct="%1.0f%%", startangle=90,
    colors=sns.color_palette("pastel", len(labels_r)),
    textprops={"fontsize": 9})
for at in autotexts:
    at.set_fontweight("bold")
ax.set_title("How Are Annotators Recruited?\n(human annotations)", fontweight="bold")
fig.tight_layout()
_save(fig, "12_recruitment_methods")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 13 : Expertise level distribution
# ═════════════════════════════════════════════════════════════════════════
print("Figure 13 - Expertise levels ...")
expertise_vals = collect_human_values(records_41, "expertise_level")
exp_counts: dict[str, int] = {}
for e in expertise_vals:
    # shorten labels
    short_e = e.replace("(e.g. Expert)", "(Expert)").replace(
        "(e.g. Student in the relevant field)", "(Student)").replace(
        "(e.g. Crowd)", "(Crowd)")
    exp_counts[short_e] = exp_counts.get(short_e, 0) + 1

fig, ax = plt.subplots(figsize=(7, 4))
labels_e = sorted(exp_counts, key=exp_counts.get, reverse=True)
vals_e = [exp_counts[l] for l in labels_e]
bars = ax.bar(labels_e, vals_e,
              color=["#e74c3c" if "Not" in l else "#2ecc71" if "High" in l
                     else "#f39c12" if "Med" in l else "#3498db"
                     for l in labels_e],
              edgecolor="white")
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.1,
            str(int(h)), ha="center", fontweight="bold")
ax.set_ylabel("Count")
ax.set_title("Annotator Expertise Level\n(human annotations)", fontweight="bold")
fig.tight_layout()
_save(fig, "13_expertise_levels")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 14 : Demographics reporting transparency score
# ═════════════════════════════════════════════════════════════════════════
print("Figure 14 - Demographics transparency ...")
demo_fields = ["age_reported", "gender_reported", "nation_origin_reported",
               "nation_residence_reported", "education_reported",
               "political_orientation_reported"]
demo_labels_short = ["Age", "Gender", "Nation\nOrigin", "Nation\nResidence",
                     "Education", "Political\nOrientation"]

yes_counts = []
no_counts = []
for f in demo_fields:
    vals = collect_human_values(records_41, f)
    y = sum(1 for v in vals if v.lower() == "yes")
    n = sum(1 for v in vals if v.lower() == "no")
    yes_counts.append(y)
    no_counts.append(n)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(demo_fields))
w = 0.4
ax.bar(x - w / 2, yes_counts, w, label="Reported (Yes)", color=C_GOOD, edgecolor="white")
ax.bar(x + w / 2, no_counts, w, label="Not Reported (No)", color=C_BAD, edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(demo_labels_short)
ax.set_ylabel("Annotation Pairs")
ax.set_title("How Transparent Are Papers About Annotator Demographics?\n(human annotations)",
             fontweight="bold")
ax.legend()
# Add percentage labels
for i in range(len(demo_fields)):
    total = yes_counts[i] + no_counts[i]
    if total > 0:
        pct = yes_counts[i] / total
        ax.text(i - w / 2, yes_counts[i] + 0.2, f"{pct:.0%}",
                ha="center", fontsize=9, fontweight="bold", color=C_GOOD)
fig.tight_layout()
_save(fig, "14_demographics_transparency")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 15 : Per-paper demographics transparency score (stacked)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 15 - Per-paper transparency score ...")
paper_demo: dict[str, dict] = {}
for rec in records_41:
    pid = rec["_paper"]
    if pid in paper_demo:
        continue  # one per paper
    for st in rec.get("aligned_subtasks", []):
        human = st.get("human", {})
        score = sum(1 for f in demo_fields if str(human.get(f, "")).lower() == "yes")
        paper_demo[pid] = {"score": score, "max": len(demo_fields)}
        break

papers_sorted = sorted(paper_demo, key=lambda p: paper_demo[p]["score"])
scores = [paper_demo[p]["score"] for p in papers_sorted]
max_score = len(demo_fields)

fig, ax = plt.subplots(figsize=(9, 6))
colors_s = [sns.color_palette("RdYlGn", max_score + 1)[s] for s in scores]
ax.barh(papers_sorted, scores, color=colors_s, edgecolor="white")
ax.set_xlim(0, max_score + 0.5)
ax.set_xticks(range(max_score + 1))
ax.set_xlabel(f"Demographics Fields Reported (out of {max_score})")
ax.set_title("Per-Paper Demographic Transparency Score", fontweight="bold")
for i, s in enumerate(scores):
    ax.text(s + 0.1, i, f"{s}/{max_score}", va="center", fontsize=9)
fig.tight_layout()
_save(fig, "15_paper_transparency_score")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 16 : IAA metrics used + IAA value distribution
# ═════════════════════════════════════════════════════════════════════════
print("Figure 16 - IAA metrics & values ...")
iaa_metrics = collect_human_values(records_41, "iaa_metric_name")
metric_counts: dict[str, int] = {}
for m in iaa_metrics:
    metric_counts[m] = metric_counts.get(m, 0) + 1

iaa_raw = collect_human_values(records_41, "iaa_value")
iaa_numeric = []
for v in iaa_raw:
    try:
        iaa_numeric.append(float(v))
    except ValueError:
        pass

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5))
# Left: metric types
m_labels = sorted(metric_counts, key=metric_counts.get, reverse=True)
m_vals = [metric_counts[l] for l in m_labels]
ax_l.barh(m_labels, m_vals, color=sns.color_palette("muted", len(m_labels)), edgecolor="white")
for i, v in enumerate(m_vals):
    ax_l.text(v + 0.1, i, str(v), va="center", fontweight="bold")
ax_l.set_xlabel("Count")
ax_l.set_title("IAA Metrics Used\n(human annotations)", fontweight="bold")
ax_l.invert_yaxis()

# Right: IAA value histogram
if iaa_numeric:
    ax_r.hist(iaa_numeric, bins=np.arange(0, 1.05, 0.1), color=C_ACCENT,
              edgecolor="white", alpha=0.85)
    ax_r.axvline(np.mean(iaa_numeric), color="red", ls="--", lw=2,
                 label=f"Mean = {np.mean(iaa_numeric):.2f}")
    ax_r.axvline(np.median(iaa_numeric), color="blue", ls="--", lw=2,
                 label=f"Median = {np.median(iaa_numeric):.2f}")
    ax_r.legend()
    ax_r.set_xlabel("IAA Score")
    ax_r.set_ylabel("Count")
    ax_r.set_title("IAA Value Distribution (reported scores)", fontweight="bold")
else:
    ax_r.text(0.5, 0.5, "No numeric IAA values", ha="center", va="center",
              transform=ax_r.transAxes)
fig.tight_layout()
_save(fig, "16_iaa_metrics_values")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 17 : Where LLM and humans SYSTEMATICALLY disagree (confusion)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 17 - Systematic disagreement patterns ...")
# For each field, collect (llm_val, human_val) mismatches
mismatch_counts: dict[str, list[tuple[str, str]]] = defaultdict(list)
for rec in records_41:
    for st in rec.get("aligned_subtasks", []):
        llm = st.get("llm", {})
        human = st.get("human", {})
        for field in FIELD_LABELS:
            lv = llm.get(field)
            hv = human.get(field)
            if lv is None or hv is None:
                continue
            ls = str(lv).strip().lower() if not isinstance(lv, list) else str(lv)
            hs = str(hv).strip().lower() if not isinstance(hv, list) else str(hv)
            if ls != hs:
                # readable
                lv_s = str(lv) if not isinstance(lv, list) else ", ".join(str(x) for x in lv)
                hv_s = str(hv) if not isinstance(hv, list) else ", ".join(str(x) for x in hv)
                mismatch_counts[field].append((lv_s[:40], hv_s[:40]))

# Pick the fields with the most mismatches
worst_fields = sorted(mismatch_counts, key=lambda f: len(mismatch_counts[f]), reverse=True)[:6]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes_flat = axes.flatten()
for idx, field in enumerate(worst_fields):
    ax = axes_flat[idx]
    pairs = mismatch_counts[field]
    # Count unique (llm, human) pairs
    pair_counts: dict[tuple, int] = {}
    for p in pairs:
        pair_counts[p] = pair_counts.get(p, 0) + 1
    top_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:5]

    labels_p = [f"LLM: {p[0][:22]}\nHuman: {p[1][:22]}" for p, _ in top_pairs]
    counts_p = [c for _, c in top_pairs]

    ax.barh(labels_p, counts_p, color=C_BAD, alpha=0.75, edgecolor="white")
    ax.set_xlabel("Count")
    ax.set_title(f"{pretty(field)}\n({len(pairs)} mismatches)", fontsize=10, fontweight="bold")
    ax.invert_yaxis()

fig.suptitle("Top Systematic Disagreements: What Does GPT-4.1 Get Wrong?\n"
             "(most common LLM vs Human mismatch pairs per field)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
_save(fig, "17_systematic_disagreements")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 18 : Human annotator inter-consistency (same paper, diff humans)
# ═════════════════════════════════════════════════════════════════════════
print("Figure 18 - Human inter-annotator consistency ...")
# Group records by paper
paper_records: dict[str, list[dict]] = defaultdict(list)
for rec in records_41:
    paper_records[rec["_paper"]].append(rec)

# For papers with 2+ annotators, measure how consistent the HUMAN annotations are
consistency_data: dict[str, float] = {}
for pid, recs in paper_records.items():
    if len(recs) < 2:
        continue
    # pairwise agreement between human annotations
    agree = 0
    total = 0
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            for st_i in recs[i].get("aligned_subtasks", []):
                hi = st_i.get("human", {})
                for st_j in recs[j].get("aligned_subtasks", []):
                    hj = st_j.get("human", {})
                    for field in FIELD_LABELS:
                        vi = hi.get(field)
                        vj = hj.get(field)
                        if vi is None or vj is None:
                            continue
                        vi_n = str(vi).strip().lower() if not isinstance(vi, list) else tuple(sorted(str(x).strip().lower() for x in vi))
                        vj_n = str(vj).strip().lower() if not isinstance(vj, list) else tuple(sorted(str(x).strip().lower() for x in vj))
                        total += 1
                        if vi_n == vj_n:
                            agree += 1
    if total > 0:
        consistency_data[pid] = agree / total

if consistency_data:
    fig, ax = plt.subplots(figsize=(9, 5))
    pids = sorted(consistency_data, key=consistency_data.get)
    cons_rates = [consistency_data[p] for p in pids]
    n_ann = [len(paper_records[p]) for p in pids]
    colors_c2 = [sns.color_palette("coolwarm_r", as_cmap=True)(r) for r in cons_rates]
    ax.barh([f"{p}  ({n_ann[i]} ann.)" for i, p in enumerate(pids)],
            cons_rates, color=colors_c2, edgecolor="white")
    for i, v in enumerate(cons_rates):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlabel("Human Inter-Annotator Consistency")
    ax.set_title("How Consistent Are Different Humans on the Same Paper?\n"
                 "(pairwise agreement across human annotations)",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "18_human_inter_consistency")
else:
    print("  (skipped - no multi-annotator papers)")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 19 : Compensation landscape
# ═════════════════════════════════════════════════════════════════════════
print("Figure 19 - Compensation landscape ...")
comp_data = []
for rec in records_41:
    pid = rec["_paper"]
    for st in rec.get("aligned_subtasks", []):
        human = st.get("human", {})
        comp = human.get("compensation", "Not reported")
        curr = human.get("payment_currency", "Not reported")
        if comp.lower() not in ("not reported", "na"):
            comp_data.append({"paper": pid, "compensation": comp,
                              "currency": curr, "annotator": rec["_annotator"]})

if comp_data:
    fig, ax = plt.subplots(figsize=(10, max(3, len(comp_data) * 0.5 + 1)))
    # Group unique compensation descriptions
    seen = set()
    unique_comp = []
    for c in comp_data:
        key = (c["paper"], c["compensation"])
        if key not in seen:
            seen.add(key)
            unique_comp.append(c)

    labels_comp = [f"{c['paper']}" for c in unique_comp]
    descs = [f"{c['compensation']}  ({c['currency']})" for c in unique_comp]

    y_pos = np.arange(len(unique_comp))
    bars = ax.barh(y_pos, [1] * len(unique_comp),
                   color=sns.color_palette("Set3", len(unique_comp)), edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_comp, fontsize=9)
    ax.set_xlim(0, 1.5)
    ax.get_xaxis().set_visible(False)
    for i, d in enumerate(descs):
        ax.text(0.05, i, d, va="center", fontsize=9, fontweight="bold")
    ax.set_title("Annotator Compensation Across Papers\n(human-reported values)",
                 fontweight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "19_compensation_landscape")
else:
    print("  (skipped - no compensation data)")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 20 : LLM bias pattern - "Not reported" overuse
# ═════════════════════════════════════════════════════════════════════════
print("Figure 20 - LLM 'Not reported' bias ...")
nr_human: dict[str, int] = {}
nr_llm: dict[str, int] = {}
total_per_field: dict[str, int] = {}

for rec in records_41:
    for st in rec.get("aligned_subtasks", []):
        llm = st.get("llm", {})
        human = st.get("human", {})
        for field in FIELD_LABELS:
            lv = str(llm.get(field, "")).strip().lower()
            hv = str(human.get(field, "")).strip().lower()
            total_per_field[field] = total_per_field.get(field, 0) + 1
            if "not reported" in lv or lv == "na":
                nr_llm[field] = nr_llm.get(field, 0) + 1
            if "not reported" in hv or hv == "na":
                nr_human[field] = nr_human.get(field, 0) + 1

fig, ax = plt.subplots(figsize=(11, 8))
y = np.arange(len(all_fields))
bar_h = 0.35
rates_nr_llm = [nr_llm.get(f, 0) / max(total_per_field.get(f, 1), 1) for f in all_fields]
rates_nr_human = [nr_human.get(f, 0) / max(total_per_field.get(f, 1), 1) for f in all_fields]

ax.barh(y + bar_h / 2, rates_nr_llm, bar_h, label="LLM says 'Not reported/NA'",
        color=C_GPT41, edgecolor="white", alpha=0.8)
ax.barh(y - bar_h / 2, rates_nr_human, bar_h, label="Human says 'Not reported/NA'",
        color=C_GPT5, edgecolor="white", alpha=0.8)

ax.set_yticks(y)
ax.set_yticklabels([pretty(f) for f in all_fields])
ax.set_xlim(0, 1.1)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Fraction marked 'Not reported' or 'NA'")
ax.set_title("'Not Reported' Frequency: LLM vs Human\n"
             "(Does the LLM hallucinate values or miss reported ones?)",
             fontweight="bold")
ax.legend(loc="lower right")
ax.invert_yaxis()
fig.tight_layout()
_save(fig, "20_not_reported_bias")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 21 : Quality control & training coverage
# ═════════════════════════════════════════════════════════════════════════
print("Figure 21 - Quality & training coverage ...")
qc_fields = ["annotator_training", "quality_control_filtering",
             "disagreement_resolution_adjudication", "crowd_qualifications_screening"]
qc_labels = ["Training", "Quality\nFiltering", "Disagreement\nResolution",
             "Crowd\nScreening"]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(qc_fields))
yes_qc = []
no_qc = []
na_qc = []
for f in qc_fields:
    vals = collect_human_values(records_41, f)
    y_c = sum(1 for v in vals if v.lower() == "yes")
    n_c = sum(1 for v in vals if v.lower() == "no")
    na_c = sum(1 for v in vals if v.lower() in ("na", "not reported"))
    yes_qc.append(y_c)
    no_qc.append(n_c)
    na_qc.append(na_c)

w = 0.25
ax.bar(x - w, yes_qc, w, label="Yes", color=C_GOOD, edgecolor="white")
ax.bar(x, no_qc, w, label="No", color=C_BAD, edgecolor="white")
ax.bar(x + w, na_qc, w, label="NA / Not reported", color="#bdc3c7", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(qc_labels)
ax.set_ylabel("Annotation Pairs")
ax.set_title("Quality Control & Training Practices\n(human annotations)", fontweight="bold")
ax.legend()
fig.tight_layout()
_save(fig, "21_quality_control_coverage")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 22 : Venues over time
# ═════════════════════════════════════════════════════════════════════════
print("Figure 22 - Venue & year distribution ...")
venue_year: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
for rec in records_41:
    pid = rec["_paper"]
    # parse year and venue
    parts = pid.split(".")
    if len(parts) >= 2:
        year = parts[0]
        venue = parts[1].split("-")[0]
    else:
        year = "unknown"
        venue = "unknown"
    venue_year[venue][year] += 1

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5))

# Left: venue counts
venues = sorted(venue_year.keys())
venue_totals = {v: sum(venue_year[v].values()) for v in venues}
v_sorted = sorted(venue_totals, key=venue_totals.get, reverse=True)
ax_l.barh(v_sorted, [venue_totals[v] for v in v_sorted],
          color=sns.color_palette("Set1", len(v_sorted)), edgecolor="white")
for i, v in enumerate(v_sorted):
    ax_l.text(venue_totals[v] + 0.1, i, str(venue_totals[v]),
              va="center", fontweight="bold")
ax_l.set_xlabel("Annotation Pairs")
ax_l.set_title("Papers by Venue", fontweight="bold")
ax_l.invert_yaxis()

# Right: year counts
year_counts: dict[str, int] = defaultdict(int)
for rec in records_41:
    year = rec["_paper"].split(".")[0]
    year_counts[year] += 1
years = sorted(year_counts)
ax_r.bar(years, [year_counts[y] for y in years],
         color=sns.color_palette("Blues", len(years)), edgecolor="white")
for i, y in enumerate(years):
    ax_r.text(i, year_counts[y] + 0.1, str(year_counts[y]),
              ha="center", fontweight="bold")
ax_r.set_xlabel("Publication Year")
ax_r.set_ylabel("Annotation Pairs")
ax_r.set_title("Papers by Year", fontweight="bold")
fig.tight_layout()
_save(fig, "22_venue_year_distribution")

# ═════════════════════════════════════════════════════════════════════════
# FIGURE 23 : Annotation scale bubble chart
# ═════════════════════════════════════════════════════════════════════════
print("Figure 23 - Annotation scale ...")
scale_data = []
for rec in records_41:
    pid = rec["_paper"]
    for st in rec.get("aligned_subtasks", []):
        human = st.get("human", {})
        try:
            n_items = int(human.get("total_annotated_items", "0"))
        except ValueError:
            n_items = 0
        try:
            n_ann = int(human.get("total_annotators", "0"))
        except ValueError:
            n_ann = 0
        if n_items > 0 and n_ann > 0:
            # avoid duplicates per paper
            if not any(s["paper"] == pid for s in scale_data):
                scale_data.append({"paper": pid, "items": n_items,
                                   "annotators": n_ann})

if len(scale_data) >= 2:
    fig, ax = plt.subplots(figsize=(9, 7))
    items = [s["items"] for s in scale_data]
    anns = [s["annotators"] for s in scale_data]
    ax.scatter(anns, items, s=200, color=C_ACCENT, edgecolors="black",
               linewidths=0.5, zorder=3, alpha=0.8)
    for s in scale_data:
        ax.annotate(s["paper"], (s["annotators"], s["items"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=7.5)
    ax.set_xlabel("Total Annotators")
    ax.set_ylabel("Total Annotated Items")
    ax.set_title("Annotation Scale: Items vs Annotators per Paper",
                 fontweight="bold")
    ax.set_yscale("log")
    fig.tight_layout()
    _save(fig, "23_annotation_scale")
else:
    print("  (skipped - not enough data points)")

print()
print(f"All figures saved to: {OUT_DIR}")
