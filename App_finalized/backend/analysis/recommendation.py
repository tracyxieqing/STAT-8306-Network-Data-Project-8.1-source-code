# -*- coding: utf-8 -*-
"""
Recommendation System Module — three-engine edition (replaces the old naive
skill-overlap matcher).

Engines
-------
1. ``knn_baseline``        — traditional KNN over the 128-d TF-IDF node-feature
   space; the final score blends **cosine similarity** (feature space) and
   **Jaccard score** (student skill-set vs posting skill-set).
2. ``llm_gnn_neighborhood``— LLM-enhanced feature learning + GNN neighborhood
   weight aggregation: an LLM (OpenAI-compatible proxy or DashScope Qwen)
   grounds the resume onto knowledge-graph skill/concept nodes; a one-hop GNN
   layer aggregates each posting's skill/concept neighborhood with softmax
   attention weights conditioned on the student embedding. Falls back to
   deterministic lexical grounding when no LLM is reachable, so the app works
   fully offline.
3. ``gcn_knowledge_graph`` — pre-trained 2-layer GCN
   (H = A_hat·ReLU(A_hat·X·W1)·W2) trained on the full knowledge graph with a
   link-reconstruction objective; weights persisted in
   ``data/gcn_pretrained.npz`` and reloaded at inference.

The legacy API of the old module (``set_data``, ``recommend`` returning
``recommended_jobs`` / ``skill_gaps`` / ``suggested_courses``, and
``analyze_skill_gap``) is preserved so existing pages keep working.
"""
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parent.parent.parent
GCN_WEIGHTS_PATH = APP_ROOT / "backend" / "data" / "gcn_pretrained.npz"


def _norm_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def _get_llm_client():
    """Return (client, model) for an OpenAI-compatible endpoint, or (None, None).

    Preference order: DashScope Qwen (if DASHSCOPE_API_KEY set) -> generic
    OPENAI_API_KEY/OPENAI_API_BASE -> None (lexical fallback).
    """
    try:
        from openai import OpenAI
    except ImportError:
        return None, None
    dash_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if dash_key and dash_key != "YOUR_DASHSCOPE_API_KEY":
        return (OpenAI(api_key=dash_key,
                       base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
                "qwen-plus")
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAI(), os.environ.get("RECOMMENDER_LLM_MODEL", "gpt-5-mini")
    return None, None


class RecommenderSystem:
    """Three-engine job posting recommender over the CDS knowledge graph."""

    def __init__(self, data_loader=None):
        # Lazy import to avoid circulars when used standalone
        if data_loader is None:
            from backend.data.data_loader import DataLoader  # type: ignore
            data_loader = DataLoader()
        self.dl = data_loader
        self.client, self.llm_model = _get_llm_client()
        self._emb_cache: Dict[str, np.ndarray] = {}
        self._ground_cache: Dict[str, List[str]] = {}

        # legacy holders (populated by set_data or from the loader)
        self.jobs_data: List[Dict] = []
        self.skills_data: List[str] = []
        self.courses_data: List[Dict] = []

        self._build_index()

    # ------------------------------------------------------------------ setup
    def _build_index(self):
        dl = self.dl
        self.node_ids = list(dl.feature_index.keys())
        self.node_pos = dict(dl.feature_index)
        self.X = dl.features  # already L2-normalized

        self.posting_ids = [n for n in self.node_ids if n.startswith("posting:")]
        self.posting_pos = np.array([self.node_pos[p] for p in self.posting_ids])
        posting_df = dl.nodes["posting"]
        if posting_df.index.name != "posting_id" and "posting_id" in posting_df.columns:
            posting_df = posting_df.set_index("posting_id")
        self.posting_meta = posting_df

        # posting -> neighbor (skill/concept) lists, with w_norm weights
        pk = dl.edges[dl.edges["source"].str.startswith("posting:")]
        self.posting_neighbors: Dict[str, List[str]] = (
            pk.groupby("source")["target"].apply(list).to_dict()
        )

        self.skill_nodes = [n for n in self.node_ids if n.startswith("skill:")]
        self.concept_nodes = [n for n in self.node_ids if n.startswith("concept:")]

        # posting skill-token sets for Jaccard
        self._posting_skill_sets: Dict[str, set] = {}
        for pid in self.posting_ids:
            try:
                s = self.posting_meta.loc[pid, "skills"]
            except KeyError:
                s = ""
            toks = set()
            if pd.notna(s) and s != "NA":
                toks = {_norm_skill(x) for x in str(s).split(";") if x.strip()}
            self._posting_skill_sets[pid] = toks

        # KNN engine (sklearn if available, else brute-force cosine)
        try:
            from sklearn.neighbors import NearestNeighbors
            self.knn = NearestNeighbors(metric="cosine")
            self.knn.fit(self.X[self.posting_pos])
        except ImportError:
            self.knn = None

        # pre-trained GCN
        self.A_hat = self._build_normalized_adjacency()
        self.gcn_W1, self.gcn_W2 = self._load_or_pretrain_gcn()
        H = self._gcn_forward(self.X)
        n = np.linalg.norm(H, axis=1, keepdims=True)
        n[n == 0] = 1.0
        self.gcn_H = H / n

    # ------------------------------------------------ LLM-enhanced grounding
    def _llm_ground_resume(self, resume_text: str, n_nodes: int = 12) -> List[str]:
        if resume_text in self._ground_cache:
            return self._ground_cache[resume_text]
        candidates = self.concept_nodes + self.skill_nodes
        content = ""
        if self.client is not None:
            prompt = (
                "You are a feature-learning module of a job recommender system "
                "for HKU CDS students. Given the resume below, select the "
                f"{n_nodes} knowledge-graph node IDs that best represent this "
                "student's competencies. Choose ONLY from the provided list and "
                "return ONLY a comma-separated list of node IDs, exactly as "
                f"written.\n\nResume:\n{resume_text[:6000]}\n\n"
                f"Available node IDs:\n{', '.join(candidates)}"
            )
            try:
                kwargs = dict(model=self.llm_model,
                              messages=[{"role": "user", "content": prompt}],
                              max_completion_tokens=2000)
                if self.llm_model and self.llm_model.startswith("gpt-5"):
                    kwargs["extra_body"] = {"reasoning": {"effort": "minimal"}}
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
            except Exception as e:  # graceful offline fallback
                print(f"[LLM] grounding failed ({e}); lexical fallback")

        selected = [c.strip() for c in content.split(",") if c.strip() in self.node_pos]
        if not selected:
            toks = {_norm_skill(t) for t in re.split(r"[,;\s/|]+", resume_text)}
            # also try bigrams of the raw skill phrases
            selected = [n for n in candidates if n.split(":", 1)[1] in toks]
            if len(selected) < 4:
                # substring matching as a last resort
                low = resume_text.lower()
                extra = [n for n in candidates
                         if n.split(":", 1)[1].replace("_", " ") in low]
                selected = list(dict.fromkeys(selected + extra))
            selected = selected[:n_nodes]
        self._ground_cache[resume_text] = selected
        return selected

    def _student_text(self, profile: Dict[str, Any]) -> str:
        return json.dumps(
            {k: profile.get(k, []) for k in ("skills", "courses", "projects", "internships")},
            ensure_ascii=False, default=str,
        )

    def _student_embedding(self, profile: Dict[str, Any], use_gcn_space: bool = False) -> np.ndarray:
        text = self._student_text(profile)
        key = f"{text}|gcn={use_gcn_space}"
        if key in self._emb_cache:
            return self._emb_cache[key]
        grounded = self._llm_ground_resume(text)
        space = self.gcn_H if use_gcn_space else self.X
        if grounded:
            idx = [self.node_pos[g] for g in grounded]
            emb = space[idx].mean(axis=0)
        else:
            emb = np.zeros(space.shape[1], dtype=np.float32)
        n = np.linalg.norm(emb)
        if n > 0:
            emb = emb / n
        self._emb_cache[key] = emb
        return emb

    def grounded_nodes(self, profile: Dict[str, Any]) -> List[str]:
        """Public: KG nodes the student's resume grounds onto (for the UI)."""
        return self._llm_ground_resume(self._student_text(profile))

    # ------------------------------------------------------------- formatting
    def _student_skill_set(self, profile: Dict[str, Any]) -> set:
        return {_norm_skill(s) for s in profile.get("skills", []) if str(s).strip()}

    def _matched_missing(self, profile: Dict[str, Any], pid: str):
        stu = self._student_skill_set(profile)
        req = self._posting_skill_sets.get(pid, set())
        matched = sorted(req & stu)
        missing = sorted(req - stu)
        return matched, missing

    def _format(self, profile, pid, score, method, extra: Optional[Dict] = None) -> Dict[str, Any]:
        row = self.posting_meta.loc[pid]
        matched, missing = self._matched_missing(profile, pid)
        out = {
            "posting_id": pid,
            "title": str(row["title"]),
            "job_category": str(row["job_id"]).replace("job:", ""),
            "required_skills": str(row["skills"]),
            "match_score": round(float(score), 4),
            "matched_skills": matched,
            "missing_skills": missing,
            "method": method,
        }
        if extra:
            out.update(extra)
        return out

    # ============================================================== engine 1
    def recommend_knn(self, profile: Dict[str, Any], top_k: int = 5,
                      beta: float = 0.5) -> List[Dict]:
        """Traditional KNN baseline: score = beta·cosine + (1-beta)·Jaccard."""
        emb = self._student_embedding(profile)
        P = self.X[self.posting_pos]
        cosine = P @ emb                                        # (n_postings,)

        stu = self._student_skill_set(profile)
        jaccard = np.zeros(len(self.posting_ids), dtype=np.float32)
        if stu:
            for k, pid in enumerate(self.posting_ids):
                req = self._posting_skill_sets.get(pid, set())
                if req:
                    inter = len(req & stu)
                    if inter:
                        jaccard[k] = inter / len(req | stu)

        score = beta * cosine + (1.0 - beta) * jaccard
        top = np.argsort(-score)[:top_k]
        return [
            self._format(profile, self.posting_ids[i], score[i], "knn_baseline",
                         {"cosine_similarity": round(float(cosine[i]), 4),
                          "jaccard_score": round(float(jaccard[i]), 4)})
            for i in top
        ]

    # ============================================================== engine 2
    def recommend_gnn_llm(self, profile: Dict[str, Any], top_k: int = 5,
                          alpha: float = 0.6) -> List[Dict]:
        """LLM-enhanced features + GNN neighborhood weight aggregation.

        score(u, p) = <e_u, alpha·x_p + (1-alpha)·Σ_j a_j·x_j>, where the
        attention weights a_j = softmax_j(<x_j, e_u>) are conditioned on the
        student embedding (per-student neighborhood weighting).
        """
        emb = self._student_embedding(profile)
        scores = np.empty(len(self.posting_ids), dtype=np.float32)
        for k, pid in enumerate(self.posting_ids):
            x_p = self.X[self.node_pos[pid]]
            neigh = [n for n in self.posting_neighbors.get(pid, []) if n in self.node_pos]
            if neigh:
                N = self.X[[self.node_pos[n] for n in neigh]]
                att = N @ emb
                att = np.exp(att - att.max())
                att = att / att.sum()
                agg = att @ N
                h_p = alpha * x_p + (1.0 - alpha) * agg
            else:
                h_p = x_p
            n = np.linalg.norm(h_p)
            scores[k] = float(emb @ (h_p / n)) if n > 0 else 0.0
        top = np.argsort(-scores)[:top_k]
        return [
            self._format(profile, self.posting_ids[i], scores[i], "llm_gnn_neighborhood")
            for i in top
        ]

    # ============================================================== engine 3
    def _build_normalized_adjacency(self):
        from scipy import sparse
        n = len(self.node_ids)
        rows, cols, vals = [], [], []
        e = self.dl.edges
        for s, t, w in e[["source", "target", "w_norm"]].itertuples(index=False):
            if s in self.node_pos and t in self.node_pos:
                i, j = self.node_pos[s], self.node_pos[t]
                rows += [i, j]
                cols += [j, i]
                vals += [float(w), float(w)]
        A = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        A = A + sparse.eye(n, format="csr")
        d = np.asarray(A.sum(axis=1)).flatten()
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        D = sparse.diags(d_inv_sqrt)
        return (D @ A @ D).tocsr()

    def _gcn_forward(self, X: np.ndarray) -> np.ndarray:
        H1 = self.A_hat @ (X @ self.gcn_W1)
        H1 = np.maximum(H1, 0.0)
        return self.A_hat @ (H1 @ self.gcn_W2)

    def _load_or_pretrain_gcn(self, hidden: int = 64, out: int = 32,
                              epochs: int = 60, lr: float = 0.05, n_neg: int = 5):
        if GCN_WEIGHTS_PATH.exists():
            z = np.load(GCN_WEIGHTS_PATH)
            print(f"[GCN] Loaded pre-trained weights from {GCN_WEIGHTS_PATH}")
            return z["W1"].astype(np.float32), z["W2"].astype(np.float32)

        print("[GCN] Pre-training 2-layer GCN (link reconstruction)...")
        rng = np.random.default_rng(8306)
        d_in = self.X.shape[1]
        W1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        W2 = (rng.standard_normal((hidden, out)) * np.sqrt(2.0 / hidden)).astype(np.float32)

        e = self.dl.edges
        pos = np.array(
            [(self.node_pos[s], self.node_pos[t])
             for s, t in e[["source", "target"]].itertuples(index=False)
             if s in self.node_pos and t in self.node_pos],
            dtype=np.int64,
        )
        n_nodes = len(self.node_ids)
        for ep in range(epochs):
            Z1 = self.A_hat @ (self.X @ W1)
            H1 = np.maximum(Z1, 0.0)
            Z2 = self.A_hat @ (H1 @ W2)
            src, dst = pos[:, 0], pos[:, 1]
            neg = rng.integers(0, n_nodes, size=(len(pos), n_neg))
            pos_logit = np.einsum("ij,ij->i", Z2[src], Z2[dst])
            neg_logit = np.einsum("ij,ikj->ik", Z2[src], Z2[neg])
            sig_p = 1.0 / (1.0 + np.exp(-np.clip(pos_logit, -30, 30)))
            sig_n = 1.0 / (1.0 + np.exp(-np.clip(neg_logit, -30, 30)))
            loss = float(-np.log(sig_p + 1e-9).mean() - np.log(1 - sig_n + 1e-9).mean())
            gZ2 = np.zeros_like(Z2)
            gp = (sig_p - 1.0)[:, None]
            np.add.at(gZ2, src, gp * Z2[dst])
            np.add.at(gZ2, dst, gp * Z2[src])
            gn = sig_n[:, :, None]
            np.add.at(gZ2, src, (gn * Z2[neg]).sum(axis=1))
            np.add.at(gZ2, neg.reshape(-1), (gn * Z2[src][:, None, :]).reshape(-1, Z2.shape[1]))
            gZ2 /= len(pos)
            gH1W2 = self.A_hat.T @ gZ2
            gW2 = H1.T @ gH1W2
            gH1 = gH1W2 @ W2.T
            gZ1 = gH1 * (Z1 > 0)
            gXW1 = self.A_hat.T @ gZ1
            gW1 = self.X.T @ gXW1
            W1 -= lr * gW1.astype(np.float32)
            W2 -= lr * gW2.astype(np.float32)
            if ep % 10 == 0 or ep == epochs - 1:
                print(f"[GCN]   epoch {ep:3d}  loss {loss:.4f}")
        np.savez(GCN_WEIGHTS_PATH, W1=W1, W2=W2)
        print(f"[GCN] Saved pre-trained weights to {GCN_WEIGHTS_PATH}")
        return W1, W2

    def recommend_gcn_kg(self, profile: Dict[str, Any], top_k: int = 5) -> List[Dict]:
        """Knowledge-graph recommendation with pre-trained GCN embeddings."""
        emb = self._student_embedding(profile, use_gcn_space=True)
        stu_nodes = {f"skill:{s}" for s in self._student_skill_set(profile)}
        stu_nodes &= set(self.node_pos)
        e = self.dl.edges
        direct = e[e["target"].isin(stu_nodes)]
        direct_counts = direct[direct["source"].str.startswith("posting:")]["source"].value_counts()

        P = self.gcn_H[self.posting_pos]
        scores = P @ emb
        if len(direct_counts) > 0:
            boost = np.array(
                [1.0 + 0.1 * min(direct_counts.get(pid, 0), 5) for pid in self.posting_ids],
                dtype=np.float32,
            )
            scores = scores * boost
        top = np.argsort(-scores)[:top_k]
        return [
            self._format(profile, self.posting_ids[i], scores[i], "gcn_knowledge_graph")
            for i in top
        ]

    # ==================================================== unified entry points
    def recommend_all_methods(self, profile: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        """Run all three engines; JSON-style output."""
        return {
            "student_name": profile.get("student_name", "Unknown"),
            "program": profile.get("program", "Unknown"),
            "top_k": top_k,
            "grounded_nodes": self.grounded_nodes(profile),
            "recommendations": {
                "knn_baseline": self.recommend_knn(profile, top_k),
                "llm_gnn_neighborhood": self.recommend_gnn_llm(profile, top_k),
                "gcn_knowledge_graph": self.recommend_gcn_kg(profile, top_k),
            },
        }

    # ------------------------------------------------------ legacy-compatible
    def set_data(self, jobs=None, skills=None, courses=None):
        """Legacy no-op kept for backward compatibility with old callers."""
        self.jobs_data = jobs or []
        self.skills_data = skills or []
        self.courses_data = courses or []

    def recommend(self, student_profile: Dict[str, Any], top_k: int = 10,
                  method: str = "llm_gnn_neighborhood") -> Dict[str, Any]:
        """Legacy-shaped output backed by the new engines."""
        engine = {
            "knn_baseline": self.recommend_knn,
            "llm_gnn_neighborhood": self.recommend_gnn_llm,
            "gcn_knowledge_graph": self.recommend_gcn_kg,
        }.get(method, self.recommend_gnn_llm)
        recs = engine(student_profile, top_k)

        gap_counter: Counter = Counter()
        for r in recs:
            for s in r["missing_skills"]:
                gap_counter[s] += 1
        skill_gaps = [{"skill": s, "frequency": c} for s, c in gap_counter.most_common(10)]

        return {
            "recommended_jobs": [
                {
                    "title": r["title"],
                    "description": "",
                    "skills": r["required_skills"],
                    "match_score": r["match_score"],
                    "matched_skills": r["matched_skills"],
                    "missing_skills": r["missing_skills"],
                    "posting_id": r["posting_id"],
                    "job_category": r["job_category"],
                    "method": r["method"],
                }
                for r in recs
            ],
            "skill_gaps": skill_gaps,
            "suggested_courses": self._suggest_courses_for_skills(
                [g["skill"] for g in skill_gaps]),
        }

    def _suggest_courses_for_skills(self, missing_skills: List[str], top_n: int = 5) -> List[Dict]:
        """Course suggestions from real course->skill / course->concept edges."""
        if not missing_skills:
            return []
        skill_ids = {f"skill:{_norm_skill(s)}" for s in missing_skills}
        e = self.dl.edges
        teach = e[(e["relation"] == "teaches") & (e["target"].isin(skill_ids))]
        course_scores: Counter = Counter()
        course_skills: Dict[str, List[str]] = {}
        for s, t, w in teach[["source", "target", "w_norm"]].itertuples(index=False):
            course_scores[s] += float(w)
            course_skills.setdefault(s, []).append(t.split(":", 1)[1])
        out = []
        for cid, sc in course_scores.most_common(top_n):
            meta = self.dl.node_meta.get(cid, {})
            out.append({
                "course_code": meta.get("code", cid),
                "course_title": meta.get("title", ""),
                "relevant_skills": course_skills.get(cid, []),
                "credits": meta.get("credits", ""),
                "relevance": round(sc, 3),
            })
        return out

    def analyze_skill_gap(self, job_title: str, student_skills: List[str]) -> Dict[str, Any]:
        """Legacy API: skill gap for a specific posting title."""
        pm = self.posting_meta
        hit = pm[pm["title"].str.lower() == job_title.lower()]
        if hit.empty:
            hit = pm[pm["title"].str.lower().str.contains(job_title.lower(), na=False)]
        if hit.empty:
            return {"error": "Job not found"}
        pid = hit.index[0]
        req = self._posting_skill_sets.get(pid, set())
        stu = {_norm_skill(s) for s in student_skills}
        matched = sorted(req & stu)
        missing = sorted(req - stu)
        return {
            "job_title": str(hit.iloc[0]["title"]),
            "posting_id": pid,
            "required_skills": sorted(req),
            "student_skills": student_skills,
            "matched_skills": matched,
            "missing_skills": missing,
            "match_percentage": len(matched) / len(req) * 100 if req else 0.0,
        }
