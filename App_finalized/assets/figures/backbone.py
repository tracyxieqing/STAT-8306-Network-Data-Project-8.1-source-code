"""Shared backbone-graph loader for visualization and network analysis.

The *backbone* is the knowledge map without the 3,088 individual posting
nodes: courses, concepts, skills, job categories, certificates, industries.
Posting information is not lost - it is aggregated into (a) a `demand`
attribute per concept/skill node (number of postings requiring it) and
(b) job->concept/skill "demanded_with" edges (top requirements per job
category, weighted by posting counts).

Weight standardization (documented in docs/models_design_details.md):
every relation's raw weights live on a different scale (ordinal 1-3 grades,
cosine similarities, posting counts), so each edge also carries `w_norm` in
(0, 1]:  graded weights w/3; cosine kept as-is; demand counts
log1p(count)/log1p(max count per relation). ML methods and the visual edge
widths both consume `w_norm`, never the raw mixture.
"""

import csv
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "backend" / "data"

TYPE_COLOR = {  # fixed categorical order of the validated palette
    "course": "#2a78d6", "concept": "#1baf7a", "skill": "#eda100",
    "industry": "#008300", "job": "#4a3aa7", "certificate": "#e87ba4",
}


def _rows(name):
    with open(DATA / name, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def load_backbone(top_concepts_per_job=6, top_skills_per_job=4):
    """Return (nodes, edges).

    nodes: {node_id: {type, label, color, **attrs}}
    edges: list of {u, v, relation, weight, w_norm}
    """
    nodes = {}
    for r in _rows("nodes_courses.csv"):
        nodes[r["course_id"]] = {
            "type": "course", "label": r["code"], "title": r["title"],
            "depth": int(r["prereq_depth"]), "color": TYPE_COLOR["course"]}
    for r in _rows("nodes_concepts.csv"):
        nodes[r["concept_id"]] = {
            "type": "concept", "label": r["name"], "domain": r["domain"],
            "tier": r["tier"], "color": TYPE_COLOR["concept"]}
    for r in _rows("nodes_skills.csv"):
        nodes[r["skill_id"]] = {
            "type": "skill", "label": r["name"], "kind": r["kind"],
            "color": TYPE_COLOR["skill"]}
    for r in _rows("nodes_jobs.csv"):
        nodes[r["job_id"]] = {
            "type": "job", "label": r["name"],
            "industries": r["typical_industries"],
            "color": TYPE_COLOR["job"]}
    for r in _rows("nodes_certificates.csv"):
        nodes[r["cert_id"]] = {
            "type": "certificate", "label": r["name"],
            "color": TYPE_COLOR["certificate"]}
    for r in _rows("nodes_industries.csv"):
        nodes[r["industry_id"]] = {
            "type": "industry", "label": r["name"],
            "color": TYPE_COLOR["industry"]}

    # --- aggregate posting demand -------------------------------------
    posting_job = {r["source"]: r["target"] for r in _rows("edges_posting_job.csv")}
    demand = Counter()          # concept/skill -> total posting count
    job_demand = Counter()      # (job, concept/skill) -> posting count
    for fname in ("edges_posting_concept.csv", "edges_posting_skill.csv"):
        for r in _rows(fname):
            demand[r["target"]] += 1
            j = posting_job.get(r["source"])
            if j:
                job_demand[(j, r["target"])] += 1
    for nid, cnt in demand.items():
        if nid in nodes:
            nodes[nid]["demand"] = cnt

    # --- structural edges (skip references to nodes outside backbone) --
    edges = []

    def add(u, v, relation, weight, w_norm):
        if u in nodes and v in nodes and u != v:
            edges.append({"u": u, "v": v, "relation": relation,
                          "weight": weight, "w_norm": w_norm})

    graded = [("edges_course_concept.csv", "teaches"),
              ("edges_course_skill.csv", "teaches"),
              ("edges_concept_job.csv", "required_by"),
              ("edges_concept_certificate.csv", "tested_in"),
              ("edges_concept_industry.csv", "valued_in"),
              ("edges_course_prereq.csv", "prerequisite"),
              ("edges_course_mutex.csv", "mutually_exclusive")]
    for fname, rel in graded:
        for r in _rows(fname):
            w = float(r["weight"])
            add(r["source"], r["target"], rel, w, w / 3.0)
    for r in _rows("edges_course_similarity.csv"):
        w = float(r["weight"])           # cosine, already in (0, 1)
        add(r["source"], r["target"], "similar_to", w, w)

    max_jd = max(job_demand.values(), default=1)
    per_job_c, per_job_s = Counter(), Counter()
    for (j, t), cnt in job_demand.most_common():
        is_skill = t.startswith("skill:")
        quota = per_job_s if is_skill else per_job_c
        limit = top_skills_per_job if is_skill else top_concepts_per_job
        if quota[j] < limit:
            quota[j] += 1
            add(j, t, "demanded_with", cnt,
                math.log1p(cnt) / math.log1p(max_jd))

    return nodes, edges
