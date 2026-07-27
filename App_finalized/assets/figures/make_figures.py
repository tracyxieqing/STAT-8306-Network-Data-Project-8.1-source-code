"""Generate slide figures for the group presentation from the graph data.

Outputs PNG files (200 dpi, white background - drop straight into PPT) into
docs/figures/:

  fig1_schema.png        knowledge-map schema (node types + relations)
  fig2_ego_subgraph.png  real example: Data Scientist -> concepts -> courses
  fig3_pipeline.png      data-engineering pipeline flow
  fig4_funnel.png        posting cleaning/classification funnel
  fig5_prereq_depth.png  prerequisite-depth distribution (courses)
  fig6_top_demand.png    most-demanded concepts/skills across postings

Needs matplotlib (and networkx is NOT required - layouts are manual so the
figures are deterministic). Each figure is wrapped in try/except so one
failure does not stop the rest.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
except ImportError:
    sys.exit("matplotlib is required: pip3 install matplotlib")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated palette (light mode) - categorical slots in fixed order
BLUE, AQUA, YELLOW, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
VIOLET, RED, MAGENTA, ORANGE = "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]  # ordinal blue ramp

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def tidy(ax, xgrid=False):
    """Recessive chart chrome: no top/right spines, hairline grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote docs/figures/{name}")


# --- Fig 1: schema ------------------------------------------------------
def fig_schema():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    nodes = {  # label: (x, y, color, sublabel)
        "Course\n(278)": (-2.3, 0.7, BLUE, ""),
        "Concept\n(75)": (0.0, 0.7, AQUA, "domain x tier labels"),
        "Posting\n(3,088)": (2.3, 0.7, ORANGE, ""),
        "Skill\n(20)": (0.0, -0.9, YELLOW, ""),
        "Job category\n(10)": (2.3, -0.9, VIOLET, ""),
        "Certificate\n(10)": (-1.15, -0.9, MAGENTA, ""),
        "Industry\n(8)": (-2.3, -0.9, GREEN, ""),
    }
    arrows = [  # (from, to, label, rad, label_x, label_y)
        ("Course\n(278)", "Concept\n(75)", "teaches (464)", 0.0, -1.15, 0.84),
        ("Posting\n(3,088)", "Concept\n(75)", "requires (17,013)", 0.0,
         1.15, 0.84),
        ("Course\n(278)", "Skill\n(20)", "teaches", 0.15, -1.5, -0.02),
        ("Posting\n(3,088)", "Skill\n(20)", "requires", -0.15, 1.62, 0.02),
        ("Posting\n(3,088)", "Job category\n(10)", "belongs_to (3,045)", 0.0,
         2.72, -0.12),
        ("Concept\n(75)", "Job category\n(10)", "required_by (183)", -0.2,
         0.82, -0.62),
        ("Concept\n(75)", "Certificate\n(10)", "tested_in (62)", 0.15,
         -0.45, -0.4),
        ("Concept\n(75)", "Industry\n(8)", "valued_in (52)", 0.3,
         -1.9, 0.28),
    ]
    pos = {k: (v[0], v[1]) for k, v in nodes.items()}
    for a, b, lbl, rad, lx, ly in arrows:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     connectionstyle=f"arc3,rad={rad}", color=MUTED,
                     lw=1.4, mutation_scale=14, shrinkA=34, shrinkB=34))
        ax.text(lx, ly, lbl, ha="center", fontsize=8.5, color=INK2,
                style="italic")
    for lbl, (x, y, c, sub) in nodes.items():
        ax.scatter([x], [y], s=3300, color=c, zorder=3, edgecolors=SURFACE,
                   linewidths=2)
        display = ("Job\ncategory\n(10)" if lbl.startswith("Job category")
                   else lbl)
        ax.text(x, y, display, ha="center", va="center", fontsize=8.6,
                zorder=4, color="white", fontweight="bold")
        if sub:
            ax.text(x, y - 0.42, sub, ha="center", fontsize=7.5, color=MUTED)
    ax.text(-2.3, 1.25, "prerequisite (241) - similar_to (367) - "
            "mutually_exclusive (60)", ha="center", fontsize=8, color=INK2,
            style="italic")
    ax.annotate("", xy=(-2.62, 1.06), xytext=(-1.98, 1.06),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2,
                                connectionstyle="arc3,rad=0.6"))
    ax.set_xlim(-3.2, 3.3)
    ax.set_ylim(-1.6, 1.55)
    ax.axis("off")
    ax.set_title("Course-Job Knowledge Map: 3,528 nodes / 21,487 edges",
                 fontsize=13, color=INK, pad=12)
    save(fig, "fig1_schema.png")


# --- Fig 2: real ego subgraph ------------------------------------------
def fig_ego(job_id="job:data_scientist", n_concepts=6, n_courses=8):
    import math
    names = {r["concept_id"]: r["name"] for r in rows("nodes_concepts.csv")}
    top = sorted((r for r in rows("edges_concept_job.csv")
                  if r["target"] == job_id),
                 key=lambda r: -float(r["weight"]))[:n_concepts]
    concepts = [r["source"] for r in top]
    teach = Counter()
    course_links = []
    for r in rows("edges_course_concept.csv"):
        if r["target"] in concepts:
            course_links.append((r["source"], r["target"], float(r["weight"])))
            teach[r["source"]] += float(r["weight"])
    courses = [c for c, _ in teach.most_common(n_courses)]
    course_links = [(c, k) for c, k, _ in course_links if c in courses]

    fig, ax = plt.subplots(figsize=(10, 6.2))
    pos = {job_id: (0.0, 0.0)}
    for i, cid in enumerate(concepts):
        a = math.pi * (0.15 + 0.7 * i / max(len(concepts) - 1, 1))
        pos[cid] = (2.1 * math.cos(a), 1.5 * math.sin(a))
    for i, cc in enumerate(courses):
        a = math.pi * (0.05 + 0.9 * i / max(len(courses) - 1, 1))
        pos[cc] = (4.1 * math.cos(a), 2.6 * math.sin(a))
    for cc, k in course_links:
        ax.plot(*zip(pos[cc], pos[k]), color=GRID, lw=1.1, zorder=1)
    for k in concepts:
        ax.plot(*zip(pos[k], pos[job_id]), color=BASE, lw=1.6, zorder=1)
    ax.scatter(*pos[job_id], s=2600, color=VIOLET, zorder=3,
               edgecolors=SURFACE, linewidths=2)
    ax.text(*pos[job_id], "Data\nScientist", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold", zorder=4)
    for k in concepts:
        x, y = pos[k]
        ax.scatter([x], [y], s=1500, color=AQUA, zorder=3,
                   edgecolors=SURFACE, linewidths=2)
        ax.text(x, y, names.get(k, k).replace(" ", "\n", 1), ha="center",
                va="center", fontsize=7, color="white", zorder=4)
    for cc in courses:
        x, y = pos[cc]
        ax.scatter([x], [y], s=1500, color=BLUE, zorder=3,
                   edgecolors=SURFACE, linewidths=2)
        ax.text(x, y, cc.split(":")[1], ha="center", va="center",
                fontsize=6.4, color="white", zorder=4)
    xs = [p[0] for p in pos.values()]
    ys2 = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys2) - 0.6, max(ys2) + 0.6)
    ax.axis("off")
    ax.set_title("Recommendation as graph paths: "
                 "job - required concepts - teaching courses",
                 fontsize=12.5, color=INK, pad=10)
    save(fig, "fig2_ego_subgraph.png")


# --- Fig 3: pipeline ----------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    steps = [
        ("Raw data", "syllabus PDFs\n+ 5,464 postings", MUTED),
        ("extract_\ncomponents", "fill missing fields\nin-source only, NA rule",
         SEQ[0]),
        ("build_course\n/ postings", "parse prereqs,\nclassify, link", SEQ[1]),
        ("build_\nfeatures", "128-d text\nembeddings", SEQ[2]),
        ("validate_\ngraph", "IDs, dangling edges,\nweights -> exit code",
         SEQ[3]),
    ]
    for i, (title, sub, c) in enumerate(steps):
        x = i * 2.05
        ax.add_patch(plt.Rectangle((x, 0.35), 1.7, 1.05, facecolor=c,
                                   edgecolor="none"))
        ax.text(x + 0.85, 1.08, title, ha="center", va="center", fontsize=9.5,
                color="white" if i else INK2, fontweight="bold")
        ax.text(x + 0.85, 0.12, sub, ha="center", va="top", fontsize=7.8,
                color=INK2)
        if i:
            ax.annotate("", xy=(x, 0.88), xytext=(x - 0.35, 0.88),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6))
    ax.text(9.9, 1.75, "deterministic: two runs = byte-identical output",
            ha="right", fontsize=8.5, color=INK2, style="italic")
    ax.set_xlim(-0.2, 10.15)
    ax.set_ylim(-0.75, 2.0)
    ax.axis("off")
    ax.set_title("Reproducible data-engineering pipeline (Python stdlib only)",
                 fontsize=12.5, color=INK, pad=8)
    save(fig, "fig3_pipeline.png")


# --- Fig 4: funnel ------------------------------------------------------
def fig_funnel():
    kept = sum(1 for _ in rows("nodes_postings.csv"))
    classified = len({r["source"] for r in rows("edges_posting_job.csv")})
    covered = len({r["source"] for r in rows("edges_posting_concept.csv")}
                  | {r["source"] for r in rows("edges_posting_skill.csv")})
    raw = 5464  # 2,273 + 3,191 source rows before dedup (run log)
    stages = [("Raw postings collected", raw),
              ("After dedup + cleaning", kept),
              ("Classified into 10 job categories", classified),
              ("Linked to concepts/skills", covered)]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ys = range(len(stages))[::-1]
    for y, (lbl, v), c in zip(ys, stages, SEQ):
        ax.barh(y, v, height=0.58, color=c)
        ax.text(v + 60, y, f"{v:,}" + ("" if v == raw else
                f"  ({v / kept:.0%})" if v != kept else ""),
                va="center", fontsize=9, color=INK2)
        ax.text(-80, y, lbl, ha="right", va="center", fontsize=9.5, color=INK)
    ax.set_yticks([])
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(0, raw * 1.16)
    ax.set_title("Posting data: cleaning and linkage funnel", fontsize=12.5,
                 color=INK, pad=10)
    save(fig, "fig4_funnel.png")


# --- Fig 5: prerequisite depth -----------------------------------------
def fig_depth():
    depth = Counter(int(r["prereq_depth"]) for r in rows("nodes_courses.csv"))
    ks = sorted(depth)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(ks, [depth[k] for k in ks], width=0.62, color=BLUE)
    for k in ks:
        ax.text(k, depth[k] + 4, str(depth[k]), ha="center", fontsize=9,
                color=INK2)
    tidy(ax)
    ax.set_xticks(ks)
    ax.set_xlabel("Prerequisite depth (longest chain)")
    ax.set_ylabel("Courses")
    ax.set_title("Prerequisite depth validates the 3-tier concept design",
                 fontsize=12, color=INK, pad=10)
    save(fig, "fig5_prereq_depth.png")


# --- Fig 6: top demanded concepts/skills -------------------------------
def fig_demand(n=12):
    names = {r["concept_id"]: r["name"] for r in rows("nodes_concepts.csv")}
    names |= {r["skill_id"]: r["name"] for r in rows("nodes_skills.csv")}
    demand = Counter()
    for f in ("edges_posting_concept.csv", "edges_posting_skill.csv"):
        demand.update(r["target"] for r in rows(f))
    top = demand.most_common(n)[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    labels = [names.get(k, k) for k, _ in top]
    colors = [AQUA if k.startswith("concept:") else YELLOW for k, _ in top]
    ax.barh(range(len(top)), [v for _, v in top], height=0.62, color=colors)
    ax.set_yticks(range(len(top)), labels, fontsize=9)
    for i, (_, v) in enumerate(top):
        ax.text(v + 12, i, f"{v:,}", va="center", fontsize=8.5, color=INK2)
    tidy(ax, xgrid=True)
    ax.set_xticks([])
    ax.scatter([], [], color=AQUA, label="Concept", s=60)
    ax.scatter([], [], color=YELLOW, label="Tool skill", s=60)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"Most-demanded concepts & skills across "
                 f"{sum(1 for _ in rows('nodes_postings.csv')):,} postings",
                 fontsize=12, color=INK, pad=10)
    save(fig, "fig6_top_demand.png")


if __name__ == "__main__":
    for fn in (fig_schema, fig_ego, fig_pipeline, fig_funnel, fig_depth,
               fig_demand):
        try:
            fn()
        except Exception as exc:          # keep going; report at the end
            print(f"  ! {fn.__name__} failed: {exc}")
    print("done - figures in docs/figures/")
