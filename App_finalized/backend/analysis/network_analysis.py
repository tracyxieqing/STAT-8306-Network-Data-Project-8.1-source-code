# -*- coding: utf-8 -*-
"""
Network Analysis Module — knowledge-graph edition (Jingbo's part).

Builds the analysis graph from the *real* knowledge-graph edge tables (with
standardized weights ``w_norm``) instead of the old ad-hoc graph, and adds:

* interactive-map export (nodes/edges JSON for the frontend renderer, with
  node color = type, node size = posting demand, edge width = w_norm)
* four centralities (degree / PageRank / betweenness / closeness) computed on
  the backbone with 1/w distances for path-based measures + written
  interpretations of what each measure means for the curriculum/market graph
* diameter and path-length analysis of the largest connected component
* radar-plot data: demand of each skill across industries projected through
  job categories: demand(s,i) = Σ_j demand(s,j)·1[i∈industries(j)]/|industries(j)|
* skill-demand vs curriculum-coverage gap table

The heavy posting layer (3,088 nodes) is aggregated into a "backbone" for
visualization and path-based centralities, mirroring
scripts/backbone.py from the analysis package: each concept/skill receives a
``demand`` attribute (number of postings requiring it) and each job category
keeps its top demanded concepts/skills as ``demanded_with`` edges.
"""
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd


class NetworkAnalyzer:
    def __init__(self, data_loader=None):
        if data_loader is None:
            from backend.data.data_loader import DataLoader  # type: ignore
            data_loader = DataLoader()
        self.dl = data_loader
        self.graph: Optional[nx.Graph] = None          # full graph (all nodes)
        self.backbone: Optional[nx.Graph] = None       # postings aggregated
        self._demand: Dict[str, int] = {}
        self._build_full_graph()
        self._build_backbone()

    # ------------------------------------------------------------------ build
    def _build_full_graph(self):
        G = nx.Graph()
        for nid, meta in self.dl.node_meta.items():
            G.add_node(nid, **{k: v for k, v in meta.items() if not pd.isna(v) if isinstance(v, (str, int, float, bool))})
        for s, t, rel, w, wn in self.dl.edges[
                ["source", "target", "relation", "weight", "w_norm"]].itertuples(index=False):
            if s in G and t in G:
                G.add_edge(s, t, relation=rel, weight=float(w), w_norm=float(wn))
        self.graph = G

    def _build_backbone(self, top_concepts: int = 6, top_skills: int = 4):
        """Aggregate the posting layer into demand attributes + demanded_with edges."""
        e = self.dl.edges
        posting_req = e[(e["relation"] == "requires") &
                        (e["source"].str.startswith("posting:"))]
        # demand per concept/skill
        demand = posting_req["target"].value_counts().to_dict()
        self._demand = demand

        # posting -> job category mapping
        pj = e[e["relation"] == "belongs_to"]
        posting_job = dict(zip(pj["source"], pj["target"]))

        # per-job-category demand counts
        job_target_counts: Dict[str, Counter] = defaultdict(Counter)
        for s, t in posting_req[["source", "target"]].itertuples(index=False):
            j = posting_job.get(s)
            if j:
                job_target_counts[j][t] += 1

        B = nx.Graph()
        keep_types = {"job", "skill", "concept", "course", "industry", "certificate"}
        for nid, meta in self.dl.node_meta.items():
            if meta["type"] in keep_types:
                attrs = {k: v for k, v in meta.items()
                         if isinstance(v, (str, int, float, bool)) and not pd.isna(v)}
                attrs["demand"] = int(demand.get(nid, 0))
                B.add_node(nid, **attrs)

        # structural (non-posting) edges
        for s, t, rel, w, wn in self.dl.edges[
                ["source", "target", "relation", "weight", "w_norm"]].itertuples(index=False):
            if s.startswith("posting:") or t.startswith("posting:"):
                continue
            if s in B and t in B:
                B.add_edge(s, t, relation=rel, weight=float(w), w_norm=float(wn))

        # aggregated demand edges job -> top concepts/skills
        max_count = max((c for cnt in job_target_counts.values() for c in cnt.values()), default=1)
        for j, cnt in job_target_counts.items():
            if j not in B:
                continue
            concepts = [(t, c) for t, c in cnt.most_common() if t.startswith("concept:")][:top_concepts]
            skills = [(t, c) for t, c in cnt.most_common() if t.startswith("skill:")][:top_skills]
            for t, c in concepts + skills:
                if t in B:
                    wn = math.log1p(c) / math.log1p(max_count)
                    B.add_edge(j, t, relation="demanded_with", weight=float(c), w_norm=float(wn))
        self.backbone = B

    # ------------------------------------------------------------- legacy API
    def get_knowledge_graph(self):
        return self.backbone

    def get_full_graph(self):
        return self.graph

    # -------------------------------------------------------------- map export
    def export_map_data(self, max_nodes: int = 450) -> Dict[str, Any]:
        """Nodes/edges JSON for the interactive frontend map."""
        B = self.backbone
        TYPE_COLOR = {"course": "#2a78d6", "concept": "#1baf7a", "skill": "#eda100",
                      "industry": "#008300", "job": "#4a3aa7", "certificate": "#d4699e"}
        nodes, edges = [], []
        for nid, a in B.nodes(data=True):
            t = a.get("type", "unknown")
            size = 14 if t == "job" else max(6, min(26, 6 + 3 * math.log1p(a.get("demand", 0))))
            tooltip = [f"<b>{a.get('label', nid)}</b>", f"type: {t}"]
            if t == "concept":
                tooltip.append(f"domain: {a.get('domain','')} / tier: {a.get('tier','')}")
                tooltip.append(f"posting demand: {a.get('demand',0)}")
            elif t == "skill":
                tooltip.append(f"kind: {a.get('kind','')}")
                tooltip.append(f"posting demand: {a.get('demand',0)}")
            elif t == "course":
                tooltip.append(f"prereq depth: {a.get('prereq_depth','')}")
                tooltip.append(f"programs: {a.get('programs','')}")
            elif t == "job":
                tooltip.append(f"industries: {a.get('typical_industries','')}")
            nodes.append({"id": nid, "label": a.get("label", nid), "type": t,
                          "color": TYPE_COLOR.get(t, "#888888"), "size": size,
                          "demand": a.get("demand", 0),
                          "title": "<br>".join(str(x) for x in tooltip)})
        EDGE_COLOR = {"demanded_with": "#9ec5f4", "prerequisite": "#c3c2b7",
                      "mutually_exclusive": "#e07a7a", "similar_to": "#d9d4c8"}
        for s, t, a in B.edges(data=True):
            edges.append({"source": s, "target": t,
                          "relation": a.get("relation", ""),
                          "weight": a.get("weight", 1.0),
                          "w_norm": round(a.get("w_norm", 1.0), 3),
                          "color": EDGE_COLOR.get(a.get("relation"), "#cccccc"),
                          "width": max(0.5, 4.0 * a.get("w_norm", 0.5))})
        return {"nodes": nodes, "edges": edges,
                "counts": {"nodes": len(nodes), "edges": len(edges)}}

    # ------------------------------------------------------------- centrality
    def compute_centrality(self, top_n: int = 10) -> Dict[str, Any]:
        B = self.backbone
        if B is None or len(B) == 0:
            return {"error": "empty graph"}
        # distance = 1/w for path-based measures
        for u, v, a in B.edges(data=True):
            a["dist"] = 1.0 / max(a.get("w_norm", 1e-6), 1e-6)

        deg = nx.degree_centrality(B)
        pr = nx.pagerank(B, weight="w_norm")
        btw = nx.betweenness_centrality(B, weight="dist", normalized=True)
        clo = nx.closeness_centrality(B, distance="dist")

        def top(d):
            return sorted(d.items(), key=lambda kv: -kv[1])[:top_n]

        label = lambda n: B.nodes[n].get("label", n)
        fmt = lambda pairs: [{"node": n, "label": label(n),
                              "type": B.nodes[n].get("type", ""),
                              "score": round(v, 4)} for n, v in pairs]
        return {
            "top_by_degree": top(deg),
            "top_by_betweenness": top(btw),
            "top_by_pagerank": top(pr),
            "top_by_closeness": top(clo),
            "tables": {
                "degree": fmt(top(deg)),
                "pagerank": fmt(top(pr)),
                "betweenness": fmt(top(btw)),
                "closeness": fmt(top(clo)),
            },
            "interpretations": {
                "degree": ("Local connectedness — how many courses teach AND how many jobs "
                           "demand a node. Hubs here are the concepts/courses touching the most "
                           "immediate neighbours (e.g. gateway data-structure courses), i.e. the "
                           "curriculum's prerequisite hubs."),
                "pagerank": ("Global hub importance — a random surfer over weighted edges. Job "
                             "categories rank high because aggregated market demand funnels into "
                             "them; a concept ranking high via course clusters (e.g. Blockchain & "
                             "FinTech via the BASc(FinTech) cluster) is a curriculum-side signal, "
                             "not market demand."),
                "betweenness": ("Broker/gateway role — fraction of weighted shortest paths through "
                                "a node. Job categories dominate because they bridge the curriculum "
                                "side and the market side; broker concepts (e.g. Probability Theory "
                                "between the statistics curriculum and quant/DS careers) are the "
                                "topics that unlock transitions between clusters."),
                "closeness": ("Average reachability — universal-currency skills (SQL, Git, Python, "
                              "supervised learning) sit nearest to everything: whichever career a "
                              "student targets, learning them shortens the path. They belong in "
                              "every student's plan regardless of track."),
                "caveat": ("Centralities are computed on the backbone including aggregated demand "
                           "edges, so they blend curriculum structure with market demand; "
                           "recomputing on the curriculum-only subgraph isolates the former."),
            },
        }

    # ------------------------------------------------------ diameter analysis
    def diameter_analysis(self) -> Dict[str, Any]:
        B = self.backbone
        comps = sorted(nx.connected_components(B), key=len, reverse=True)
        if not comps:
            return {"error": "empty graph"}
        H = B.subgraph(comps[0]).copy()
        # unweighted diameter on the LCC (weighted eccentricity is very slow)
        ecc = nx.eccentricity(H)
        diameter = max(ecc.values())
        radius = min(ecc.values())
        center = [n for n, e in ecc.items() if e == radius][:8]
        periphery = [n for n, e in ecc.items() if e == diameter][:8]
        avg_sp = nx.average_shortest_path_length(H)
        label = lambda n: B.nodes[n].get("label", n)
        return {
            "n_components": len(comps),
            "lcc_nodes": len(H), "lcc_edges": H.number_of_edges(),
            "diameter": diameter, "radius": radius,
            "average_shortest_path": round(avg_sp, 3),
            "density": round(nx.density(H), 5),
            "center_nodes": [{"node": n, "label": label(n),
                              "type": B.nodes[n].get("type", "")} for n in center],
            "periphery_nodes": [{"node": n, "label": label(n),
                                 "type": B.nodes[n].get("type", "")} for n in periphery],
            "interpretation": (
                f"The largest component spans {len(H)} of {len(B)} backbone nodes with "
                f"diameter {diameter} and average shortest path ≈ {avg_sp:.2f}: any course, "
                "concept, skill, job or certificate is only a few hops from any other, i.e. the "
                "curriculum and the job market form one tightly-knit small world rather than "
                "disconnected islands. Center nodes (eccentricity = radius "
                f"{radius}) are the most 'reachable' anchors of the graph — good default "
                "recommendations; periphery nodes (eccentricity = diameter) are specialized "
                "leaves such as niche certificates or single-program courses, which need "
                "multi-step learning paths to reach from a typical starting profile."),
        }

    # ------------------------------------------------------------- radar data
    def radar_data(self, top_skills: int = 8) -> Dict[str, Any]:
        """demand(s,i) = Σ_j demand(s,j)·1[i∈industries(j)] / |industries(j)|."""
        e = self.dl.edges
        posting_req = e[(e["relation"] == "requires") &
                        (e["target"].str.startswith("skill:"))]
        pj = e[e["relation"] == "belongs_to"]
        posting_job = dict(zip(pj["source"], pj["target"]))

        # demand(s, j)
        sj: Dict[str, Counter] = defaultdict(Counter)
        for s, t in posting_req[["source", "target"]].itertuples(index=False):
            j = posting_job.get(s)
            if j:
                sj[t][j] += 1

        # job -> industries
        job_ind: Dict[str, List[str]] = {}
        for _, r in self.dl.nodes["job"].iterrows():
            inds = [f"industry:{x.strip()}" for x in str(r.get("typical_industries", "")).split(";") if x.strip()]
            job_ind[r.name] = inds

        industries = self.dl.nodes["industry"].index.tolist()
        ind_labels = {idx: row["name"] for idx, row in self.dl.nodes["industry"].iterrows()}

        # courses teaching each skill
        teach = e[(e["relation"] == "teaches") & (e["target"].str.startswith("skill:"))]
        courses_per_skill = teach.groupby("target")["source"].nunique().to_dict()

        totals = {s: sum(c.values()) for s, c in sj.items()}
        top = sorted(totals.items(), key=lambda kv: -kv[1])[:top_skills]

        out = []
        for skill_id, total in top:
            profile = {}
            for j, cnt in sj[skill_id].items():
                inds = job_ind.get(j, [])
                if not inds:
                    continue
                share = cnt / len(inds)
                for i in inds:
                    profile[i] = profile.get(i, 0.0) + share
            axes = [ind_labels.get(i, i) for i in industries]
            values = [round(profile.get(i, 0.0), 1) for i in industries]
            out.append({
                "skill_id": skill_id,
                "skill": self.dl.node_meta.get(skill_id, {}).get("label", skill_id),
                "total_postings": int(total),
                "courses_teaching": int(courses_per_skill.get(skill_id, 0)),
                "axes": axes,
                "values": values,
            })
        return {"radars": out,
                "note": ("Each radar is self-normalized: the shape is the relative industry "
                         "profile, absolute totals shown per skill. Industry axes are projected "
                         "through job categories, so industries attached to the largest categories "
                         "dominate every profile — a caveat of the projection."),
                "curriculum_gaps": self.curriculum_gaps()}

    def curriculum_gaps(self, top_n: int = 12) -> List[Dict[str, Any]]:
        """Skills with high posting demand but few/no CDS courses teaching them."""
        e = self.dl.edges
        posting_req = e[(e["relation"] == "requires") & (e["target"].str.startswith("skill:"))]
        demand = posting_req["target"].value_counts()
        teach = e[(e["relation"] == "teaches") & (e["target"].str.startswith("skill:"))]
        courses_per_skill = teach.groupby("target")["source"].nunique().to_dict()
        rows = []
        for skill_id, d in demand.items():
            rows.append({
                "skill": self.dl.node_meta.get(skill_id, {}).get("label", skill_id),
                "postings_demanding": int(d),
                "cds_courses_teaching": int(courses_per_skill.get(skill_id, 0)),
            })
        rows.sort(key=lambda r: (r["cds_courses_teaching"], -r["postings_demanding"]))
        return rows[:top_n]

    # ------------------------------------------------------------- legacy API
    def detect_communities(self) -> Dict[str, Any]:
        B = self.backbone
        try:
            from networkx.algorithms.community import louvain_communities, modularity
            comms = louvain_communities(B, weight="w_norm", seed=8306)
            part = {}
            for i, c in enumerate(comms):
                for n in c:
                    part[n] = i
            mod = modularity(B, comms, weight="w_norm")
            return {"num_communities": len(comms), "modularity": mod,
                    "communities": part}
        except Exception as exc:
            return {"error": f"community detection failed: {exc}"}

    def get_graph_stats(self) -> Dict[str, Any]:
        G, B = self.graph, self.backbone
        type_counts = Counter(a.get("type", "?") for _, a in G.nodes(data=True))
        rel_counts = Counter(a.get("relation", "?") for _, _, a in G.edges(data=True))
        return {
            "full_nodes": len(G), "full_edges": G.number_of_edges(),
            "backbone_nodes": len(B), "backbone_edges": B.number_of_edges(),
            "node_types": dict(type_counts),
            "relations": dict(rel_counts),
        }
