# -*- coding: utf-8 -*-
"""
Data Loader Module
Handles loading and processing of job, course, skill, and knowledge graph data.
Provides the interfaces expected by the analysis modules (recommendation,
career_planning, network_analysis, learning_resources, evaluation).
"""
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class DataLoader:
    """Loads the HKU CDS knowledge graph from CSV files under backend/data/."""

    def __init__(self) -> None:
        self.data_path: Path = Path(__file__).parent

        self.nodes: Dict[str, pd.DataFrame] = {}
        self.edges: pd.DataFrame = pd.DataFrame()
        self.node_meta: Dict[str, Dict[str, Any]] = {}
        self.feature_index: Dict[str, int] = {}
        self.features: np.ndarray = np.zeros((0, 128), dtype=np.float32)

        self._load_nodes()
        self._load_edges()
        self._load_features()

    # ------------------------------------------------------------------ nodes
    def _load_nodes(self) -> None:
        node_files = {
            "job": "nodes_jobs.csv",
            "concept": "nodes_concepts.csv",
            "industry": "nodes_industries.csv",
            "certificate": "nodes_certificates.csv",
            "course": "nodes_courses.csv",
            "skill": "nodes_skills.csv",
            "posting": "nodes_postings.csv",
        }
        for ntype, fname in node_files.items():
            fp = self.data_path / fname
            if not fp.exists():
                continue
            df = pd.read_csv(fp, dtype=str)
            df = df.fillna("")
            id_col = df.columns[0]
            df.set_index(id_col, inplace=True)
            self.nodes[ntype] = df
            for nid, row in df.iterrows():
                self.node_meta[str(nid)] = {"type": ntype, **{c: row[c] for c in df.columns if row[c] != ""}}

    # ------------------------------------------------------------------ edges
    def _load_edges(self) -> None:
        edge_files = [
            "edges_concept_job.csv",
            "edges_concept_certificate.csv",
            "edges_concept_industry.csv",
            "edges_course_concept.csv",
            "edges_course_mutex.csv",
            "edges_course_prereq.csv",
            "edges_course_similarity.csv",
            "edges_course_skill.csv",
            "edges_posting_concept.csv",
            "edges_posting_job.csv",
            "edges_posting_skill.csv",
        ]
        parts = []
        for fname in edge_files:
            fp = self.data_path / fname
            if not fp.exists():
                continue
            df = pd.read_csv(fp, dtype=str)
            df["weight"] = pd.to_numeric(df.get("weight", 1), errors="coerce").fillna(1.0)
            if "basis" not in df.columns:
                df["basis"] = ""
            parts.append(df)
        if not parts:
            self.edges = pd.DataFrame(columns=["source", "target", "relation", "weight", "w_norm", "basis"])
            return
        self.edges = pd.concat(parts, ignore_index=True)
        self.edges["w_norm"] = self._standardize_weight(self.edges)

    @staticmethod
    def _standardize_weight(df: pd.DataFrame) -> pd.Series:
        rel = df["relation"]
        w = df["weight"].astype(float)
        w_norm = w.copy()
        w_norm[rel.isin(["teaches", "required_by", "tested_in"])] = (
            w[rel.isin(["teaches", "required_by", "tested_in"])] / 3.0
        ).clip(lower=0.01)
        w_norm[rel == "requires"] = 1.0
        w_norm[rel == "demanded_with"] = (
            np.log1p(w[rel == "demanded_with"]) / np.log1p(w_norm[rel == "demanded_with"].max() or 1)
        ).clip(lower=0.01)
        sim_mask = rel == "similar_to"
        w_norm[sim_mask] = w[sim_mask].clip(0.01, 1.0)
        return w_norm.clip(0.01, 1.0)

    # ------------------------------------------------------------------ features
    def _load_features(self) -> None:
        fp = self.data_path / "features.csv"
        if not fp.exists():
            return
        df = pd.read_csv(fp, index_col=0, dtype=str)
        self.feature_index = {str(nid): i for i, nid in enumerate(df.index)}
        vals = df.astype(float).values
        norms = np.linalg.norm(vals, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.features = (vals / norms).astype(np.float32)

    # ------------------------------------------------------------------ legacy API helpers
    def get_jobs(self) -> List[Dict[str, Any]]:
        if "job" not in self.nodes:
            return []
        return [{str(k): v for k, v in row.items()} for row in self.nodes["job"].reset_index().to_dict("records")]

    def get_courses(self) -> List[Dict[str, Any]]:
        if "course" not in self.nodes:
            return []
        return [{str(k): v for k, v in row.items()} for row in self.nodes["course"].reset_index().to_dict("records")]

    def get_skills(self) -> List[str]:
        if "skill" not in self.nodes:
            return []
        return self.nodes["skill"].index.tolist()

    def get_kg_nodes(self) -> Dict[str, Dict]:
        return self.node_meta

    def get_kg_edges(self) -> List[Dict]:
        return self.edges.to_dict("records") if not self.edges.empty else []

    def get_kg_features(self):
        return self.features

    def get_kg_stats(self) -> Dict[str, Any]:
        type_counts = Counter(v.get("type", "unknown") for v in self.node_meta.values())
        rel_counts = Counter(self.edges["relation"]) if not self.edges.empty else Counter()
        return {
            "total_nodes": len(self.node_meta),
            "total_edges": len(self.edges),
            "node_types": dict(type_counts),
            "relation_types": dict(rel_counts),
        }

    def parse_resume_json(self, json_data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "student_name": json_data.get("student_name", "Unknown"),
            "school": json_data.get("school", "Unknown"),
            "program": json_data.get("program", "Unknown"),
            "study_level": json_data.get("study_level", "Unknown"),
            "courses": json_data.get("courses", []),
            "skills": json_data.get("skills", []),
            "internships": json_data.get("internships", []),
            "projects": json_data.get("projects", []),
        }

    def get_market_insights(self) -> Dict[str, Any]:
        insights: Dict[str, Any] = {"total_jobs": 0, "top_skills": [], "job_categories": []}
        if "job" not in self.nodes:
            return insights
        jobs_df = self.nodes["job"]
        insights["total_jobs"] = len(jobs_df)
        skill_counter: Counter = Counter()
        for s in jobs_df.get("skills", pd.Series([], dtype=str)).dropna():
            if s and s != "NA":
                skill_counter.update(x.strip() for x in str(s).split(";") if x.strip())
        insights["top_skills"] = [{"skill": sk, "count": c} for sk, c in skill_counter.most_common(20)]
        title_counter: Counter = Counter()
        for t in jobs_df.get("title", pd.Series([], dtype=str)).dropna():
            words = str(t).split()
            if words:
                title_counter[words[0]] += 1
        insights["job_categories"] = [{"category": cat, "count": c} for cat, c in title_counter.most_common(15)]
        return insights

    def get_concept_nodes(self) -> List[Dict]:
        return [{**v, "id": k} for k, v in self.node_meta.items() if v.get("type") == "concept"]

    def get_job_nodes(self) -> List[Dict]:
        return [{**v, "id": k} for k, v in self.node_meta.items() if v.get("type") == "job"]
