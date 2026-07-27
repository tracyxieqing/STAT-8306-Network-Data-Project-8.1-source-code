"""Radar plots: demand profile of the top tool skills across industries.

Demand of skill s in industry i is a weighted projection through job
categories (postings carry a job category; job categories carry typical
industries in nodes_jobs.csv):

    demand(s, i) = sum_j demand(s, j) * [i in industries(j)] / |industries(j)|

where demand(s, j) = number of postings of job category j requiring s.
Each radar is normalized to its own maximum (shape = relative profile, not
absolute volume; absolute totals are printed under each title). The number
of CDS courses teaching the skill is annotated as well.

Output: docs/figures/fig8_skill_radar.png
Run: .venv/bin/python scripts/make_radar.py
"""

import csv
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is required")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BLUE, INK, INK2, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def main(n_skills=6):
    skill_names = {r["skill_id"]: r["name"] for r in rows("nodes_skills.csv")}
    ind_names = {r["industry_id"]: r["name"].split(" /")[0].split(" &")[0]
                 for r in rows("nodes_industries.csv")}
    job_inds = {r["job_id"]: [f"industry:{i.strip()}" for i in
                              r["typical_industries"].split(";") if i.strip()]
                for r in rows("nodes_jobs.csv")}

    posting_job = {r["source"]: r["target"]
                   for r in rows("edges_posting_job.csv")}
    demand_sj = Counter()               # (skill, job) -> postings
    total = Counter()                   # skill -> postings
    for r in rows("edges_posting_skill.csv"):
        total[r["target"]] += 1
        j = posting_job.get(r["source"])
        if j:
            demand_sj[(j, r["target"])] += 1

    taught = Counter(r["target"] for r in rows("edges_course_skill.csv"))

    top = [s for s, _ in total.most_common(n_skills)]
    inds = sorted(ind_names)            # fixed axis order across all radars
    angles = [2 * math.pi * i / len(inds) for i in range(len(inds))]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6),
                             subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    for ax, sid in zip(axes.flat, top):
        prof = {}
        for i in inds:
            v = 0.0
            for j, jinds in job_inds.items():
                if i in jinds and demand_sj[(j, sid)]:
                    v += demand_sj[(j, sid)] / len(jinds)
            prof[i] = v
        mx = max(prof.values()) or 1.0
        vals = [prof[i] / mx for i in inds]
        ax.plot(angles + angles[:1], vals + vals[:1], color=BLUE, lw=1.8)
        ax.fill(angles + angles[:1], vals + vals[:1], color=BLUE, alpha=0.22)
        ax.set_xticks(angles)
        ax.set_xticklabels([ind_names[i] for i in inds], fontsize=7,
                           color=INK2)
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels([])
        ax.grid(color=GRID, linewidth=0.7)
        ax.spines["polar"].set_color(GRID)
        ax.set_title(f"{skill_names[sid]}\n"
                     f"{total[sid]:,} postings - taught in "
                     f"{taught.get(sid, 0)} CDS courses",
                     fontsize=9.5, color=INK, pad=14)
    fig.suptitle("Skill demand profiles across industries "
                 "(projected via job categories, each radar self-normalized)",
                 fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / "docs" / "figures" / "fig8_skill_radar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
