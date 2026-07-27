"""Build the interactive knowledge-map visualization (single HTML file).

Output: assets/figures/knowledge_map.html - open in any browser, no internet
needed (the JS library is inlined). Features:
  - node color = node type (course blue, concept green, skill yellow,
    job violet, certificate pink, industry dark green)
  - node size = posting demand (concepts/skills) or fixed by type
  - edge width = standardized weight `w_norm`; edge color by relation family
  - hover tooltip = type-specific details (tier/domain, prerequisite depth,
    demand counts, relation + raw weight on edges)
  - drag / zoom / physics layout; click a node to highlight neighbours

Run: python assets/figures/build_interactive_map.py   (from the project root)
"""
import math
import sys
from pathlib import Path

import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP_ROOT / "backend" / "data"))
from data_loader import DataLoader

try:
    from pyvis.network import Network
except ImportError:
    sys.exit("pyvis is required: pip install pyvis")

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

EDGE_COLOR = {"demanded_with": "#9ec5f4", "prerequisite": "#c3c2b7",
              "mutually_exclusive": "#e34948"}
DEFAULT_EDGE = "#e1e0d9"


def tooltip(nid, a):
    lines = [f"{a['label']}", f"type: {a['type']}"]
    if a["type"] == "concept":
        lines += [f"domain: {a['domain']}", f"tier: {a['tier']}",
                  f"demanded by {a.get('demand', 0):,} postings"]
    elif a["type"] == "skill":
        lines += [f"kind: {a['kind']}",
                  f"demanded by {a.get('demand', 0):,} postings"]
    elif a["type"] == "course":
        lines += [a.get("title", ""), f"prerequisite depth: {a.get('prereq_depth', a.get('depth', '?'))}"]
    elif a["type"] == "job":
        lines += [f"industries: {a.get('industries', '')}"]
    lines.append(nid)
    return "\n".join(lines)


def node_size(a):
    base = {"course": 9, "concept": 14, "skill": 14, "job": 26,
            "certificate": 18, "industry": 18}[a["type"]]
    if a.get("demand"):
        return base + min(16, a["demand"] ** 0.5 * 0.55)
    return base


def main():
    dl = DataLoader()
    posting_req = dl.edges[(dl.edges["relation"] == "requires") &
                           (dl.edges["source"].str.startswith("posting:"))]
    demand = posting_req["target"].value_counts().to_dict()

    pj = dl.edges[dl.edges["relation"] == "belongs_to"]
    posting_job = dict(zip(pj["source"], pj["target"]))

    job_target_counts: dict = {}
    for s, t in posting_req[["source", "target"]].itertuples(index=False):
        j = posting_job.get(s)
        if not j or j == "" or j != j:
            continue
        if j not in job_target_counts:
            job_target_counts[j] = {}
        job_target_counts[j][t] = job_target_counts[j].get(t, 0) + 1

    TYPE_COLOR = {"course": "#2a78d6", "concept": "#1baf7a", "skill": "#eda100",
                  "industry": "#008300", "job": "#4a3aa7", "certificate": "#e87ba4"}
    keep_types = {"job", "skill", "concept", "course", "industry", "certificate"}
    nodes = {}
    for nid, meta in dl.node_meta.items():
        if meta["type"] not in keep_types:
            continue
        a = {k: v for k, v in meta.items()
             if isinstance(v, (str, int, float, bool)) and not pd.isna(v) and v != ""}
        a["demand"] = int(demand.get(nid, 0))
        ntype = a["type"]
        if ntype == "course":
            a["label"] = a.get("code", nid)
        elif ntype == "concept":
            a["label"] = a.get("name", nid)
        elif ntype == "skill":
            a["label"] = a.get("name", nid)
        elif ntype == "job":
            a["label"] = a.get("name", nid)
        elif ntype == "certificate":
            a["label"] = a.get("name", nid)
        elif ntype == "industry":
            a["label"] = a.get("name", nid)
        else:
            a["label"] = nid
        nodes[nid] = a

    edges = []
    for s, t, rel, w, wn in dl.edges[
            ["source", "target", "relation", "weight", "w_norm"]].itertuples(index=False):
        if s.startswith("posting:") or t.startswith("posting:"):
            continue
        if s in nodes and t in nodes and s != t:
            edges.append({"u": s, "v": t, "relation": rel,
                          "weight": float(w), "w_norm": round(float(wn), 3)})

    max_count = max((c for cnt in job_target_counts.values() for c in cnt.values()), default=1)
    for j, cnt in job_target_counts.items():
        if j not in nodes:
            continue
        for t, c in sorted(cnt.items(), key=lambda x: -x[1])[:6]:
            if t in nodes and not t.startswith("posting:"):
                wn = math.log1p(c) / math.log1p(max_count)
                edges.append({"u": j, "v": t, "relation": "demanded_with",
                              "weight": float(c), "w_norm": round(wn, 3)})

    net = Network(height="850px", width="100%", bgcolor="#ffffff",
                  font_color="#0b0b0b", cdn_resources="in_line",
                  select_menu=True)
    for nid, a in nodes.items():
        t = a.get("type", "unknown")
        size = node_size(a)
        net.add_node(nid, label=a.get("label", nid), color=TYPE_COLOR.get(t, "#888888"),
                     size=size, title=tooltip(nid, a),
                     font={"size": 11, "color": "#52514e"})
    for e in edges:
        net.add_edge(e["u"], e["v"],
                     width=0.6 + 4.4 * e["w_norm"],
                     color=EDGE_COLOR.get(e["relation"], DEFAULT_EDGE),
                     title=f"{e['relation']} (weight {e['weight']:g}, "
                           f"normalized {e['w_norm']:.2f})")
    net.set_options("""
    {
      "physics": {
        "barnesHut": {"gravitationalConstant": -12000, "springLength": 130,
                       "springConstant": 0.02, "damping": 0.35},
        "stabilization": {"iterations": 180}
      },
      "interaction": {"hover": true, "tooltipDelay": 120,
                       "hideEdgesOnDrag": true}
    }""")
    out = OUT / "knowledge_map.html"
    net.write_html(str(out), notebook=False, open_browser=False)
    print(f"wrote {out}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    main()
