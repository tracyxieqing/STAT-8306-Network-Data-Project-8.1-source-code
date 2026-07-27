"""3-D rotatable knowledge map (single self-contained plotly HTML).

Output: docs/figures/knowledge_map_3d.html - open in any browser, drag to
spin, scroll to zoom, hover any node/edge for details.

Layout: nodes are positioned by projecting their MiniLM feature embeddings
into 3-D with t-SNE (cosine metric), so proximity reflects semantic
similarity and each category forms a community - exactly the "distance =
similarity, same category = one community" view requested. Structural edges
are drawn on top with width/opacity encoding the standardized weight; node
color encodes type; node size encodes posting demand. Hovering a node shows
type + attributes; hovering an edge midpoint shows the relation and weight.

Run: .venv/bin/python scripts/build_map_3d.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from backbone import load_backbone, TYPE_COLOR

try:
    import networkx as nx
    import numpy as np
    import plotly.graph_objects as go
except ImportError as e:
    sys.exit(f"missing dependency: {e} (.venv/bin/pip install networkx plotly)")

DATA = Path(__file__).resolve().parents[1] / "data"

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def node_hover(nid, a):
    lines = [f"<b>{a['label']}</b>", f"type: {a['type']}"]
    if a["type"] == "concept":
        lines.append(f"{a['domain']} / {a['tier']}")
        lines.append(f"demand: {a.get('demand', 0):,} postings")
    elif a["type"] == "skill":
        lines.append(f"demand: {a.get('demand', 0):,} postings")
    elif a["type"] == "course":
        lines.append(f"prereq depth: {a['depth']}")
    elif a["type"] == "job":
        lines.append("job category")
    return "<br>".join(lines)


def load_embeddings(node_ids):
    """Return {node_id: 384-d vector} for the backbone nodes."""
    feats = {}
    wanted = set(node_ids)
    with open(DATA / "features.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[0] in wanted:
                feats[row[0]] = [float(x) for x in row[1:]]
    return feats


def main():
    nodes, edges = load_backbone()

    # 3-D layout from the MiniLM embeddings (semantic communities)
    feats = load_embeddings(list(nodes))
    ids = [n for n in nodes if n in feats]
    x = np.asarray([feats[n] for n in ids], dtype=np.float32)
    print(f"laying out {len(ids)} nodes in 3-D (t-SNE on MiniLM)...")
    from sklearn.manifold import TSNE
    coords = TSNE(n_components=3, metric="cosine", init="pca",
                  perplexity=min(30, len(ids) - 1),
                  random_state=1).fit_transform(x)
    pos = {nid: coords[i] for i, nid in enumerate(ids)}
    # any node without a feature vector falls back to the origin cloud
    rng = np.random.default_rng(1)
    for nid in nodes:
        if nid not in pos:
            pos[nid] = rng.normal(0, 1, 3)

    # --- edge traces: group by weight bucket for width, plus hover pts --
    edge_x, edge_y, edge_z = [], [], []
    mid_x, mid_y, mid_z, mid_text = [], [], [], []
    for e in edges:
        x0, y0, z0 = pos[e["u"]]
        x1, y1, z1 = pos[e["v"]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        edge_z += [z0, z1, None]
        mid_x.append((x0 + x1) / 2)
        mid_y.append((y0 + y1) / 2)
        mid_z.append((z0 + z1) / 2)
        mid_text.append(
            f"{nodes[e['u']]['label']} -[{e['relation']}]-> "
            f"{nodes[e['v']]['label']}<br>weight {e['weight']:g} "
            f"(normalized {e['w_norm']:.2f})")

    traces = [go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode="lines",
        line=dict(color="rgba(140,135,129,0.35)", width=1.5),
        hoverinfo="none", showlegend=False)]
    # invisible edge-midpoint markers so edges are hoverable
    traces.append(go.Scatter3d(
        x=mid_x, y=mid_y, z=mid_z, mode="markers",
        marker=dict(size=2, color="rgba(140,135,129,0.01)"),
        text=mid_text, hovertemplate="%{text}<extra></extra>",
        showlegend=False, name="edges"))

    # --- node traces (one per type for the legend) --------------------
    for t, color in TYPE_COLOR.items():
        ns = [nid for nid, a in nodes.items() if a["type"] == t]
        if not ns:
            continue
        traces.append(go.Scatter3d(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns],
            z=[pos[n][2] for n in ns], mode="markers", name=t,
            marker=dict(
                size=[6 + min(14, nodes[n].get("demand", 0) ** 0.5 * 0.5)
                      for n in ns],
                color=color, line=dict(width=0.5, color="white"),
                opacity=0.9),
            text=[node_hover(n, nodes[n]) for n in ns],
            hovertemplate="%{text}<extra></extra>"))

    fig = go.Figure(traces)
    fig.update_layout(
        title="Course-Job Knowledge Map in 3-D (drag to rotate, scroll to "
              "zoom, hover for details)",
        template="plotly_white", width=1100, height=820,
        showlegend=True, legend=dict(title="node type"),
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                   zaxis=dict(visible=False)))
    out = OUT / "knowledge_map_3d.html"
    fig.write_html(str(out), include_plotlyjs="inline")
    print(f"wrote docs/figures/{out.name}: {len(nodes)} nodes, "
          f"{len(edges)} edges")


if __name__ == "__main__":
    main()
