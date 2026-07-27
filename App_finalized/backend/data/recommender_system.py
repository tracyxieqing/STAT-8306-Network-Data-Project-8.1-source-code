# -*- coding: utf-8 -*-
"""
recommender_system.py
=====================
Job Posting Recommender System for HKU CDS Students (STAT8306 Group Project)

Pipeline
--------
Resume PDF --> Xiaohan Wang's extractor (pdfplumber + LLM, JSON profile)
           --> RecommenderSystem (this module) --> Top-K job posting JSON

Three recommendation engines
----------------------------
1. KNN Baseline                    : cosine k-nearest-neighbour search in the
                                     128-d TF-IDF node-feature space.
2. LLM-enhanced Features + GNN     : an LLM grounds the resume onto skill /
   (neighborhood weight aggregation) concept nodes of the knowledge graph; a
                                     one-hop GNN layer aggregates each posting's
                                     skill/concept neighborhood with attention-
                                     style weights before scoring.
3. Pre-trained GCN (Knowledge Graph): a 2-layer Graph Convolutional Network
                                     (H' = ReLU(A_hat @ H @ W)) trained on the
                                     full KG with a link-reconstruction
                                     objective; weights are persisted to
                                     `gcn_pretrained.npz` and reloaded, so
                                     inference always runs on the pre-trained
                                     model.

Data: knowledge-graph CSVs under group project `data/` (postings, skills,
concepts, courses, industries, certificates + 11 edge files + 128-d features).
"""
import json
import os
import re
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from openai import OpenAI

DATA_DIR = "/home/ubuntu/projects/ooo-48f67e42/data/data"
GCN_WEIGHTS_PATH = "/home/ubuntu/gcn_pretrained.npz"

EDGE_FILES = [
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


def _norm_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


class RecommenderSystem:
    """Three-engine job posting recommender over the CDS knowledge graph."""

    def __init__(self, data_dir: str = DATA_DIR, llm_model: str = "gpt-5-mini"):
        self.data_dir = data_dir
        self.llm_model = llm_model
        self.client = OpenAI()  # built-in OpenAI-compatible proxy (env-configured)
        self._emb_cache: Dict[str, np.ndarray] = {}

        # ---------- load knowledge graph ----------
        self.postings = pd.read_csv(os.path.join(data_dir, "nodes_postings.csv"))
        self.features = pd.read_csv(os.path.join(data_dir, "features.csv"), index_col="node_id")
        self.features = self.features.astype(np.float32)

        edges = []
        for f in EDGE_FILES:
            p = os.path.join(data_dir, f)
            if os.path.exists(p):
                df = pd.read_csv(p)
                if "weight" not in df.columns:
                    df["weight"] = 1.0
                edges.append(df[["source", "target", "weight"]])
        self.edges = pd.concat(edges, ignore_index=True)

        # node bookkeeping
        self.node_ids = self.features.index.tolist()
        self.node_pos = {n: i for i, n in enumerate(self.node_ids)}
        self.posting_ids = [n for n in self.node_ids if n.startswith("posting:")]
        self.posting_pos = np.array([self.node_pos[p] for p in self.posting_ids])
        self.posting_meta = self.postings.set_index("posting_id")

        # feature matrix (L2-normalised rows for cosine geometry)
        X = self.features.values
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.X = X / norms

        # posting -> skill/concept neighborhoods (for GNN aggregation)
        pk = self.edges[self.edges["source"].str.startswith("posting:")]
        self.posting_neighbors: Dict[str, List[str]] = (
            pk.groupby("source")["target"].apply(list).to_dict()
        )

        # candidate grounding nodes for LLM feature enhancement
        self.skill_nodes = [n for n in self.node_ids if n.startswith("skill:")]
        self.concept_nodes = [n for n in self.node_ids if n.startswith("concept:")]

        # ---------- engine 1: KNN baseline ----------
        self.knn = NearestNeighbors(metric="cosine")
        self.knn.fit(self.X[self.posting_pos])

        # ---------- engine 3: pre-trained GCN ----------
        self.A_hat = self._build_normalized_adjacency()
        self.gcn_W1, self.gcn_W2 = self._load_or_pretrain_gcn()
        self.gcn_H = self._gcn_forward(self.X)          # GCN node embeddings
        h_norm = np.linalg.norm(self.gcn_H, axis=1, keepdims=True)
        h_norm[h_norm == 0] = 1.0
        self.gcn_H = self.gcn_H / h_norm

    # ==================================================================
    # LLM-enhanced feature learning
    # ==================================================================
    def _llm_ground_resume(self, resume_text: str, n_nodes: int = 12) -> List[str]:
        """Ask the LLM to ground the resume onto KG skill/concept nodes."""
        candidates = self.concept_nodes + self.skill_nodes
        prompt = f"""
You are a feature-learning module of a job recommender system for HKU CDS students.
Given the resume below, select the {n_nodes} knowledge-graph node IDs that best
represent this student's competencies. Choose ONLY from the provided list and
return ONLY a comma-separated list of node IDs, exactly as written.

Resume:
{resume_text[:6000]}

Available node IDs:
{', '.join(candidates)}
"""
        try:
            resp = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=2000,
                extra_body={"reasoning": {"effort": "minimal"}},
            )
            content = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"[LLM] grounding failed ({e}); falling back to lexical matching")
            content = ""

        selected = [c.strip() for c in content.split(",") if c.strip() in self.node_pos]
        if not selected:  # lexical fallback
            toks = set(_norm_skill(t) for t in re.split(r"[,;\s]+", resume_text))
            selected = [n for n in candidates if n.split(":", 1)[1] in toks][:n_nodes]
        return selected

    def _student_embedding(self, student_profile: Dict[str, Any], use_gcn_space: bool = False) -> np.ndarray:
        """LLM-enhanced student embedding: ground resume on KG nodes, average their features."""
        resume_text = json.dumps(
            {k: student_profile.get(k, []) for k in ("skills", "courses", "projects", "internships")},
            ensure_ascii=False,
        )
        cache_key = f"{resume_text}|gcn={use_gcn_space}"
        if cache_key in self._emb_cache:
            return self._emb_cache[cache_key]

        grounded = self._llm_ground_resume(resume_text)
        space = self.gcn_H if use_gcn_space else self.X
        if grounded:
            idx = [self.node_pos[g] for g in grounded]
            emb = space[idx].mean(axis=0)
        else:
            emb = np.zeros(space.shape[1], dtype=np.float32)
        n = np.linalg.norm(emb)
        if n > 0:
            emb = emb / n
        self._emb_cache[cache_key] = emb
        return emb

    def _matched_skills(self, student_profile: Dict[str, Any], posting_id: str) -> List[str]:
        stu = set(_norm_skill(s) for s in student_profile.get("skills", []))
        neigh = self.posting_neighbors.get(posting_id, [])
        return sorted({n.split(":", 1)[1] for n in neigh if n.startswith("skill:") and n.split(":", 1)[1] in stu})

    def _format(self, student_profile, posting_id, score, method) -> Dict[str, Any]:
        row = self.posting_meta.loc[posting_id]
        return {
            "posting_id": posting_id,
            "title": str(row["title"]),
            "job_category": str(row["job_id"]).replace("job:", ""),
            "required_skills": str(row["skills"]),
            "match_score": round(float(score), 4),
            "matched_skills": self._matched_skills(student_profile, posting_id),
            "method": method,
        }

    # ==================================================================
    # Engine 1 — KNN baseline
    # ==================================================================
    def recommend_knn(self, student_profile: Dict[str, Any], top_k: int = 5) -> List[Dict]:
        emb = self._student_embedding(student_profile)
        dist, idx = self.knn.kneighbors([emb], n_neighbors=top_k)
        return [
            self._format(student_profile, self.posting_ids[i], 1.0 - d, "knn_baseline")
            for d, i in zip(dist[0], idx[0])
        ]

    # ==================================================================
    # Engine 2 — LLM-enhanced features + GNN neighborhood weight aggregation
    # ==================================================================
    def recommend_gnn_llm(self, student_profile: Dict[str, Any], top_k: int = 5,
                          alpha: float = 0.6) -> List[Dict]:
        """
        score(u, p) = <e_u, alpha * x_p + (1-alpha) * sum_j a_j x_j>
        where a_j = softmax attention weight of neighbor j w.r.t. the student
        embedding e_u (attention-style neighborhood weight aggregation).
        """
        emb = self._student_embedding(student_profile)
        scores = np.empty(len(self.posting_ids), dtype=np.float32)

        for k, pid in enumerate(self.posting_ids):
            x_p = self.X[self.node_pos[pid]]
            neigh = [n for n in self.posting_neighbors.get(pid, []) if n in self.node_pos]
            if neigh:
                N = self.X[[self.node_pos[n] for n in neigh]]
                att = N @ emb                       # relevance of each neighbor to the student
                att = np.exp(att - att.max())
                att = att / att.sum()               # softmax neighborhood weights
                agg = att @ N                       # weighted aggregation
                h_p = alpha * x_p + (1.0 - alpha) * agg
            else:
                h_p = x_p
            n = np.linalg.norm(h_p)
            scores[k] = float(emb @ (h_p / n)) if n > 0 else 0.0

        top = np.argsort(-scores)[:top_k]
        return [
            self._format(student_profile, self.posting_ids[i], scores[i], "llm_gnn_neighborhood")
            for i in top
        ]

    # ==================================================================
    # Engine 3 — pre-trained GCN over the knowledge graph
    # ==================================================================
    def _build_normalized_adjacency(self) -> "np.ndarray":
        """A_hat = D^{-1/2} (A + I) D^{-1/2} as a sparse matrix."""
        from scipy import sparse

        n = len(self.node_ids)
        rows, cols, vals = [], [], []
        for s, t, w in self.edges[["source", "target", "weight"]].itertuples(index=False):
            if s in self.node_pos and t in self.node_pos:
                i, j = self.node_pos[s], self.node_pos[t]
                rows += [i, j]
                cols += [j, i]
                w = float(w) if pd.notna(w) else 1.0
                vals += [w, w]
        A = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        A = A + sparse.eye(n, format="csr")
        d = np.asarray(A.sum(axis=1)).flatten()
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        D = sparse.diags(d_inv_sqrt)
        return (D @ A @ D).tocsr()

    def _gcn_forward(self, X: np.ndarray) -> np.ndarray:
        """2-layer GCN: H = A_hat ReLU(A_hat X W1) W2."""
        H1 = self.A_hat @ (X @ self.gcn_W1)
        H1 = np.maximum(H1, 0.0)                    # ReLU
        return self.A_hat @ (H1 @ self.gcn_W2)

    def _load_or_pretrain_gcn(self, hidden: int = 64, out: int = 32,
                              epochs: int = 60, lr: float = 0.05, n_neg: int = 5):
        """Load pre-trained GCN weights, or pre-train once (link reconstruction) and save."""
        if os.path.exists(GCN_WEIGHTS_PATH):
            z = np.load(GCN_WEIGHTS_PATH)
            print(f"[GCN] Loaded pre-trained weights from {GCN_WEIGHTS_PATH}")
            return z["W1"].astype(np.float32), z["W2"].astype(np.float32)

        print("[GCN] Pre-training 2-layer GCN on the knowledge graph (link reconstruction)...")
        rng = np.random.default_rng(8306)
        d_in = self.X.shape[1]
        W1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        W2 = (rng.standard_normal((hidden, out)) * np.sqrt(2.0 / hidden)).astype(np.float32)

        # positive edges (indices)
        pos = np.array(
            [(self.node_pos[s], self.node_pos[t])
             for s, t in self.edges[["source", "target"]].itertuples(index=False)
             if s in self.node_pos and t in self.node_pos],
            dtype=np.int64,
        )
        n_nodes = len(self.node_ids)

        for ep in range(epochs):
            # forward
            Z1 = self.A_hat @ (self.X @ W1)
            H1 = np.maximum(Z1, 0.0)
            Z2 = self.A_hat @ (H1 @ W2)

            src, dst = pos[:, 0], pos[:, 1]
            neg = rng.integers(0, n_nodes, size=(len(pos), n_neg))

            pos_logit = np.einsum("ij,ij->i", Z2[src], Z2[dst])
            neg_logit = np.einsum("ij,ikj->ik", Z2[src], Z2[neg])

            # BCE-with-logits gradients
            sig_p = 1.0 / (1.0 + np.exp(-np.clip(pos_logit, -30, 30)))
            sig_n = 1.0 / (1.0 + np.exp(-np.clip(neg_logit, -30, 30)))
            loss = float(-np.log(sig_p + 1e-9).mean() - np.log(1 - sig_n + 1e-9).mean())

            # gradient wrt Z2
            gZ2 = np.zeros_like(Z2)
            gp = (sig_p - 1.0)[:, None]                      # d/d pos_logit
            np.add.at(gZ2, src, gp * Z2[dst])
            np.add.at(gZ2, dst, gp * Z2[src])
            gn = sig_n[:, :, None]                           # d/d neg_logit
            np.add.at(gZ2, src, (gn * Z2[neg]).sum(axis=1))
            flat_neg = neg.reshape(-1)
            np.add.at(gZ2, flat_neg, (gn * Z2[src][:, None, :]).reshape(-1, Z2.shape[1]))
            gZ2 /= len(pos)

            # backprop through the two graph-conv layers
            gH1W2 = self.A_hat.T @ gZ2                       # d loss / d (H1 @ W2)
            gW2 = H1.T @ gH1W2
            gH1 = gH1W2 @ W2.T
            gZ1 = gH1 * (Z1 > 0)
            gXW1 = self.A_hat.T @ gZ1
            gW1 = self.X.T @ gXW1

            W1 -= lr * gW1.astype(np.float32)
            W2 -= lr * gW2.astype(np.float32)
            if ep % 10 == 0 or ep == epochs - 1:
                print(f"[GCN]   epoch {ep:3d}  loss={loss:.4f}")

        np.savez(GCN_WEIGHTS_PATH, W1=W1, W2=W2)
        print(f"[GCN] Saved pre-trained weights to {GCN_WEIGHTS_PATH}")
        return W1, W2

    def recommend_gcn_kg(self, student_profile: Dict[str, Any], top_k: int = 5) -> List[Dict]:
        """Knowledge-graph recommendation with the pre-trained GCN embeddings."""
        # student embedding in GCN space = mean of grounded nodes' GCN embeddings
        emb = self._student_embedding(student_profile, use_gcn_space=True)

        # structural prior: postings directly requiring the student's skills
        stu_skill_nodes = {f"skill:{_norm_skill(s)}" for s in student_profile.get("skills", [])}
        stu_skill_nodes &= set(self.node_pos)
        direct = self.edges[self.edges["target"].isin(stu_skill_nodes)]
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
            self._format(student_profile, self.posting_ids[i], scores[i], "gcn_knowledge_graph")
            for i in top
        ]

    # ==================================================================
    # Unified entry point
    # ==================================================================
    def recommend(self, student_profile: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        """Run all three engines and return a JSON-style dict."""
        return {
            "student_name": student_profile.get("student_name", "Unknown"),
            "program": student_profile.get("program", "Unknown"),
            "top_k": top_k,
            "recommendations": {
                "knn_baseline": self.recommend_knn(student_profile, top_k),
                "llm_gnn_neighborhood": self.recommend_gnn_llm(student_profile, top_k),
                "gcn_knowledge_graph": self.recommend_gcn_kg(student_profile, top_k),
            },
        }


if __name__ == "__main__":
    with open("/home/ubuntu/xieqing_profile.json") as f:
        profile = json.load(f)
    rs = RecommenderSystem()
    print(json.dumps(rs.recommend(profile, top_k=5), indent=2))
