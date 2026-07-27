# -*- coding: utf-8 -*-
"""
Learning Resources Module — powers the "Learning Section" that follows the
recommendation page. Given the recommended postings (and the student's
profile), it assembles everything the student can study to fully fulfil the
job requirements, all from real knowledge-graph edges:

* skills       : required by the recommended postings (requires edges),
                 split into already-have vs to-learn, with the CDS courses
                 teaching each one (teaches edges)
* concepts     : required by the postings/job categories (required_by /
                 requires edges) with domain + tier and teaching courses
* courses      : the union of teaching courses, prerequisite chains resolved
                 so students see what to take first
* certificates : certificates whose tested concepts overlap the target jobs'
                 required concepts (tested_in edges)
"""
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

import pandas as pd


def _norm_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


class LearningResources:
    def __init__(self, recommender, data_loader=None):
        self.rs = recommender
        self.dl = data_loader or recommender.dl
        e = self.dl.edges
        self._teach_sk = e[(e["relation"] == "teaches") & (e["target"].str.startswith("skill:"))]
        self._teach_co = e[(e["relation"] == "teaches") & (e["target"].str.startswith("concept:"))]
        self._prereq = e[e["relation"] == "prerequisite"]
        self._tested = e[e["relation"] == "tested_in"]
        self._req_by = e[e["relation"] == "required_by"]
        self._post_co = e[(e["relation"] == "requires") & (e["target"].str.startswith("concept:"))]

    def _courses_teaching(self, target_id: str) -> List[Dict[str, Any]]:
        df = self._teach_sk if target_id.startswith("skill:") else self._teach_co
        rows = df[df["target"] == target_id]
        out = []
        for cid, w in rows[["source", "w_norm"]].itertuples(index=False):
            meta = self.dl.node_meta.get(cid, {})
            out.append({"course_id": cid, "code": meta.get("code", cid),
                        "title": meta.get("title", ""),
                        "prereq_depth": meta.get("prereq_depth", 0),
                        "importance": round(float(w), 2)})
        out.sort(key=lambda c: (-c["importance"], c["prereq_depth"]))
        return out[:5]

    def _prereq_chain(self, course_id: str, max_depth: int = 3) -> List[str]:
        chain, frontier, seen = [], [course_id], {course_id}
        for _ in range(max_depth):
            pre = self._prereq[self._prereq["target"].isin(frontier)]["source"].tolist()
            pre = [p for p in pre if p not in seen]
            if not pre:
                break
            for p in pre:
                seen.add(p)
                chain.append(self.dl.node_meta.get(p, {}).get("code", p))
            frontier = pre
        return chain

    def build_learning_section(self, profile: Dict[str, Any],
                               recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        stu = {_norm_skill(s) for s in profile.get("skills", [])}
        posting_ids = [r["posting_id"] for r in recommendations]
        job_cats = {f'job:{r["job_category"]}' for r in recommendations}

        # ------------------------------------------------------------- skills
        skill_need: Counter = Counter()
        for pid in posting_ids:
            for tok in self.rs._posting_skill_sets.get(pid, set()):
                skill_need[tok] += 1
        skills_out = []
        for tok, cnt in skill_need.most_common():
            sid = f"skill:{tok}"
            meta = self.dl.node_meta.get(sid)
            skills_out.append({
                "skill": meta.get("label", tok.replace("_", " ")) if meta else tok.replace("_", " "),
                "skill_id": sid if meta else None,
                "required_by_recommended_jobs": cnt,
                "status": "have" if tok in stu else "to_learn",
                "kind": meta.get("kind", "") if meta else "",
                "courses": self._courses_teaching(sid) if meta else [],
            })

        # ----------------------------------------------------------- concepts
        concept_need: Dict[str, float] = defaultdict(float)
        cj = self._req_by[self._req_by["target"].isin(job_cats)]
        for s, w in cj[["source", "w_norm"]].itertuples(index=False):
            concept_need[s] = max(concept_need[s], float(w))
        pc = self._post_co[self._post_co["source"].isin(posting_ids)]
        for t in pc["target"]:
            concept_need[t] = max(concept_need[t], 0.34)
        known = set(self.rs.grounded_nodes(profile))
        concepts_out = []
        for cid, w in sorted(concept_need.items(), key=lambda kv: -kv[1]):
            meta = self.dl.node_meta.get(cid, {})
            concepts_out.append({
                "concept": meta.get("label", cid), "concept_id": cid,
                "domain": meta.get("domain", ""), "tier": meta.get("tier", ""),
                "importance": round(w, 2),
                "status": "grounded" if cid in known else "to_learn",
                "courses": self._courses_teaching(cid),
            })

        # ------------------------------------------------------------ courses
        course_score: Counter = Counter()
        course_covers: Dict[str, set] = defaultdict(set)
        for item in skills_out:
            if item["status"] == "to_learn":
                for c in item["courses"]:
                    course_score[c["course_id"]] += c["importance"]
                    course_covers[c["course_id"]].add(item["skill"])
        for item in concepts_out:
            if item["status"] == "to_learn":
                for c in item["courses"]:
                    course_score[c["course_id"]] += 0.6 * c["importance"] * item["importance"]
                    course_covers[c["course_id"]].add(item["concept"])
        courses_out = []
        for cid, sc in course_score.most_common(10):
            meta = self.dl.node_meta.get(cid, {})
            courses_out.append({
                "course_id": cid, "code": meta.get("code", cid),
                "title": meta.get("title", ""), "credits": meta.get("credits", ""),
                "level": meta.get("level", ""), "programs": meta.get("programs", ""),
                "prereq_depth": meta.get("prereq_depth", 0),
                "relevance": round(sc, 2),
                "covers": sorted(course_covers[cid]),
                "prerequisites": self._prereq_chain(cid),
            })

        # ------------------------------------------------------- certificates
        cert_score: Counter = Counter()
        cert_concepts: Dict[str, set] = defaultdict(set)
        needed_concepts = set(concept_need.keys())
        tc = self._tested[self._tested["source"].isin(needed_concepts)]
        for s, t, w in tc[["source", "target", "w_norm"]].itertuples(index=False):
            cert_score[t] += float(w)
            cert_concepts[t].add(self.dl.node_meta.get(s, {}).get("label", s))
        certs_out = []
        for cid, sc in cert_score.most_common(8):
            meta = self.dl.node_meta.get(cid, {})
            certs_out.append({
                "certificate_id": cid, "name": meta.get("label", cid),
                "kind": meta.get("kind", ""),
                "description": meta.get("description", ""),
                "relevance": round(sc, 2),
                "tests_concepts": sorted(cert_concepts[cid]),
            })

        return {
            "skills": skills_out,
            "concepts": concepts_out,
            "courses": courses_out,
            "certificates": certs_out,
            "summary": {
                "skills_total": len(skills_out),
                "skills_to_learn": sum(1 for s in skills_out if s["status"] == "to_learn"),
                "concepts_total": len(concepts_out),
                "courses_suggested": len(courses_out),
                "certificates_suggested": len(certs_out),
            },
        }
