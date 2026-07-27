# -*- coding: utf-8 -*-
"""
Career Planning Module — the pipeline requested for the career-planning page:

  job recommendation --> skill-gap analysis --> course roadmap (most relevant
  first) --> personalized study plan (concept learning order) with an optional
  AI assistant narrative for different CDS student levels.

Everything is computed from real knowledge-graph edges:
* skill gap        : posting skill requirements vs student skills
* course roadmap   : courses ranked by importance-weighted coverage of the
                     missing skills/concepts (teaches edges, w_norm weights),
                     then ordered by prerequisite depth so the sequence is
                     actually takeable
* study plan       : concepts needed by the target job(s), topologically
                     ordered foundational -> intermediate -> advanced (tier),
                     within tier by demand, mapped to the courses teaching them
* AI assistant     : LLM-written personalized narrative when a key is
                     available; otherwise a deterministic template
"""
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

TIER_ORDER = {"foundational": 0, "intermediate": 1, "advanced": 2}


def _norm_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


class CareerPlanner:
    def __init__(self, recommender, data_loader=None):
        self.rs = recommender
        self.dl = data_loader or recommender.dl

    # ------------------------------------------------------------- skill gap
    def skill_gap(self, profile: Dict[str, Any],
                  recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        stu = {_norm_skill(s) for s in profile.get("skills", [])}
        gap_counter: Counter = Counter()
        per_job = []
        for r in recommendations:
            req = self.rs._posting_skill_sets.get(r["posting_id"], set())
            missing = sorted(req - stu)
            matched = sorted(req & stu)
            for m in missing:
                gap_counter[m] += 1
            per_job.append({
                "posting_id": r["posting_id"], "title": r["title"],
                "job_category": r.get("job_category", ""),
                "matched_skills": matched, "missing_skills": missing,
                "coverage": round(len(matched) / len(req), 3) if req else 1.0,
            })
        ranked_gaps = [{"skill": s, "needed_by_jobs": c}
                       for s, c in gap_counter.most_common()]
        return {"per_job": per_job, "ranked_gaps": ranked_gaps}

    # --------------------------------------------------------- course roadmap
    def course_roadmap(self, missing_skills: List[str],
                       target_job_categories: Optional[List[str]] = None,
                       top_n: int = 8) -> List[Dict[str, Any]]:
        """Courses ranked from most to least relevant for closing the gap.

        relevance(course) = Σ_skill w_norm(teaches) · gap_weight(skill)
                          + Σ_concept w_norm(teaches) · required_by(target job)
        Ties broken by lower prerequisite depth (earlier takeable first).
        """
        e = self.dl.edges
        skill_ids = {f"skill:{_norm_skill(s)}": max(1.0, missing_skills.count(s))
                     for s in missing_skills}
        gap_weight = Counter(_norm_skill(s) for s in missing_skills)

        teach_sk = e[(e["relation"] == "teaches") & (e["target"].str.startswith("skill:"))]
        teach_co = e[(e["relation"] == "teaches") & (e["target"].str.startswith("concept:"))]

        # concepts required by target job categories (importance-weighted)
        concept_need: Dict[str, float] = defaultdict(float)
        if target_job_categories:
            targets = {f"job:{c}" if not c.startswith("job:") else c
                       for c in target_job_categories}
            cj = e[(e["relation"] == "required_by") & (e["target"].isin(targets))]
            for s, w in cj[["source", "w_norm"]].itertuples(index=False):
                concept_need[s] = max(concept_need[s], float(w))

        score: Dict[str, float] = defaultdict(float)
        covers: Dict[str, List[str]] = defaultdict(list)
        for s, t, w in teach_sk[["source", "target", "w_norm"]].itertuples(index=False):
            tok = t.split(":", 1)[1]
            if tok in gap_weight:
                score[s] += float(w) * gap_weight[tok]
                covers[s].append(self.dl.node_meta.get(t, {}).get("label", tok))
        for s, t, w in teach_co[["source", "target", "w_norm"]].itertuples(index=False):
            if t in concept_need:
                score[s] += 0.6 * float(w) * concept_need[t]
                covers[s].append(self.dl.node_meta.get(t, {}).get("label", t))

        ranked = sorted(score.items(),
                        key=lambda kv: (-kv[1],
                                        self.dl.node_meta.get(kv[0], {}).get("prereq_depth", 0)))
        out = []
        for cid, sc in ranked[:top_n]:
            meta = self.dl.node_meta.get(cid, {})
            out.append({
                "course_id": cid,
                "course_code": meta.get("code", cid),
                "course_title": meta.get("title", ""),
                "credits": meta.get("credits", ""),
                "prereq_depth": meta.get("prereq_depth", 0),
                "programs": meta.get("programs", ""),
                "relevance_score": round(sc, 3),
                "covers": sorted(set(covers[cid])),
            })
        return out

    # ----------------------------------------------------------- study plan
    def study_plan(self, profile: Dict[str, Any],
                   target_job_categories: List[str],
                   study_level: str = "Undergraduate") -> Dict[str, Any]:
        """Concept learning order for the target jobs, tier-topological."""
        e = self.dl.edges
        targets = {f"job:{c}" if not str(c).startswith("job:") else c
                   for c in target_job_categories}
        cj = e[(e["relation"] == "required_by") & (e["target"].isin(targets))]

        concept_w: Dict[str, float] = defaultdict(float)
        for s, w in cj[["source", "w_norm"]].itertuples(index=False):
            concept_w[s] = max(concept_w[s], float(w))

        # demand as secondary ordering signal
        req = e[(e["relation"] == "requires") & (e["target"].str.startswith("concept:"))]
        demand = req["target"].value_counts().to_dict()

        # student's already-known concepts via grounding
        known = set(self.rs.grounded_nodes(profile))

        # course mapping for each concept
        teach = e[(e["relation"] == "teaches") & (e["target"].str.startswith("concept:"))]
        courses_for = teach.groupby("target")["source"].apply(list).to_dict()

        items = []
        for cid, w in concept_w.items():
            meta = self.dl.node_meta.get(cid, {})
            tier = meta.get("tier", "intermediate")
            items.append({
                "concept_id": cid,
                "concept": meta.get("label", cid),
                "domain": meta.get("domain", ""),
                "tier": tier,
                "importance": round(w, 3),
                "market_demand": int(demand.get(cid, 0)),
                "already_grounded": cid in known,
                "courses": [self.dl.node_meta.get(c, {}).get("label", c)
                            for c in courses_for.get(cid, [])][:4],
            })
        items.sort(key=lambda x: (TIER_ORDER.get(x["tier"], 1),
                                  -x["importance"], -x["market_demand"]))

        # level-specific pacing
        lvl = (study_level or "Undergraduate").lower()
        if "master" in lvl or "postgrad" in lvl or "msc" in lvl:
            pace = {"phase_1": "foundational refresh (weeks 1-2)",
                    "phase_2": "intermediate core (weeks 3-6)",
                    "phase_3": "advanced specialization + portfolio project (weeks 7-12)"}
        elif "phd" in lvl:
            pace = {"phase_1": "foundational audit (week 1)",
                    "phase_2": "intermediate via self-study (weeks 2-4)",
                    "phase_3": "advanced research-adjacent topics (weeks 5-10)"}
        else:
            pace = {"phase_1": "foundational courses (semester 1)",
                    "phase_2": "intermediate courses + first internship prep (semester 2)",
                    "phase_3": "advanced electives + certificates (year 2)"}

        phases = {"phase_1": [], "phase_2": [], "phase_3": []}
        for it in items:
            key = {"foundational": "phase_1", "intermediate": "phase_2",
                   "advanced": "phase_3"}.get(it["tier"], "phase_2")
            phases[key].append(it)

        return {
            "target_jobs": sorted(t.replace("job:", "") for t in targets),
            "study_level": study_level,
            "pacing": pace,
            "learning_order": items,
            "phases": phases,
        }

    # ------------------------------------------------------------ AI narrative
    def ai_assistant_text(self, profile: Dict[str, Any], plan: Dict[str, Any],
                          gaps: Dict[str, Any]) -> str:
        """LLM-personalized narrative; deterministic template as fallback."""
        client, model = self.rs.client, self.rs.llm_model
        top_gaps = [g["skill"] for g in gaps.get("ranked_gaps", [])[:6]]
        first_concepts = [i["concept"] for i in plan.get("learning_order", [])[:6]]
        if client is not None:
            try:
                prompt = (
                    "You are a career-planning assistant for HKU CDS students. Write a "
                    "concise, encouraging personalized study plan narrative (max 220 words) "
                    f"for a {plan.get('study_level','Undergraduate')} student named "
                    f"{profile.get('student_name','the student')} targeting "
                    f"{', '.join(plan.get('target_jobs', []))}. Their top skill gaps: "
                    f"{', '.join(top_gaps)}. Recommended concept order: "
                    f"{', '.join(first_concepts)}. Pacing: {json.dumps(plan.get('pacing', {}))}. "
                    "Structure as three phases. Plain text, no markdown headers.")
                kwargs = dict(model=model,
                              messages=[{"role": "user", "content": prompt}],
                              max_completion_tokens=1500)
                if model and model.startswith("gpt-5"):
                    kwargs["extra_body"] = {"reasoning": {"effort": "minimal"}}
                resp = client.chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                if text:
                    return text
            except Exception as exc:
                print(f"[CareerPlanner] LLM narrative failed ({exc}); using template")
        # deterministic template
        lvl = plan.get("study_level", "Undergraduate")
        pacing = plan.get("pacing", {})
        return (
            f"Personalized plan for {profile.get('student_name', 'you')} ({lvl}), targeting "
            f"{', '.join(plan.get('target_jobs', ['your chosen roles']))}. "
            f"Phase 1 — {pacing.get('phase_1', 'foundations')}: close the most frequent gaps "
            f"({', '.join(top_gaps[:3]) or 'core fundamentals'}) and lock in the foundational "
            f"concepts {', '.join(i['concept'] for i in plan.get('phases', {}).get('phase_1', [])[:3])}. "
            f"Phase 2 — {pacing.get('phase_2', 'core build-up')}: progress to intermediate "
            f"concepts ({', '.join(i['concept'] for i in plan.get('phases', {}).get('phase_2', [])[:3])}) "
            "through the roadmap courses, applying each one in a small project. "
            f"Phase 3 — {pacing.get('phase_3', 'specialization')}: tackle the advanced topics "
            f"({', '.join(i['concept'] for i in plan.get('phases', {}).get('phase_3', [])[:3])}), "
            "add one certificate from the learning section, and assemble a portfolio that "
            "demonstrates the exact skills the recommended postings request.")

    # ------------------------------------------------------------ full pipeline
    def full_plan(self, profile: Dict[str, Any], top_k: int = 5,
                  method: str = "llm_gnn_neighborhood") -> Dict[str, Any]:
        engine = {
            "knn_baseline": self.rs.recommend_knn,
            "llm_gnn_neighborhood": self.rs.recommend_gnn_llm,
            "gcn_knowledge_graph": self.rs.recommend_gcn_kg,
        }.get(method, self.rs.recommend_gnn_llm)
        recs = engine(profile, top_k)
        gaps = self.skill_gap(profile, recs)
        missing = [g["skill"] for g in gaps["ranked_gaps"]]
        cats = list({r["job_category"] for r in recs})
        roadmap = self.course_roadmap(missing, cats)
        plan = self.study_plan(profile, cats, profile.get("study_level", "Undergraduate"))
        narrative = self.ai_assistant_text(profile, plan, gaps)
        return {
            "student_name": profile.get("student_name", "Unknown"),
            "method": method,
            "recommendations": recs,
            "skill_gap": gaps,
            "course_roadmap": roadmap,
            "study_plan": plan,
            "ai_narrative": narrative,
        }
