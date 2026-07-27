"""Centrality analysis of the knowledge-map backbone.

Computes four complementary centralities on the standardized-weight
backbone (posting demand aggregated in; see backbone.py):

  degree      - how many direct connections (local importance)
  pagerank    - importance inherited from important neighbours (global,
                weight-aware; the "hub knowledge" measure)
  betweenness - how often a node sits on shortest paths between others
                (broker/gateway role; weights converted to distances 1/w)
  closeness   - average reachability of the rest of the graph

Outputs:
  data/reports/centrality.csv           all nodes x 4 measures
  docs/figures/fig7_centrality.png      top-12 PageRank & betweenness
Prints the top-10 per measure with node types for interpretation.

Run: .venv/bin/python scripts/analyze_centrality.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from backbone import load_backbone, TYPE_COLOR

try:
    import networkx as nx
except ImportError:
    sys.exit("networkx is required: .venv/bin/pip install networkx")

ROOT = Path(__file__).resolve().parents[1]


def build_graph():
    nodes, edges = load_backbone()
    g = nx.Graph()
    for nid, a in nodes.items():
        g.add_node(nid, **a)
    for e in edges:
        w = e["w_norm"]
        if g.has_edge(e["u"], e["v"]):      # keep the strongest parallel edge
            w = max(w, g[e["u"]][e["v"]]["weight"])
        g.add_edge(e["u"], e["v"], weight=w, distance=1.0 / max(w, 1e-6))
    return g


def main():
    g = build_graph()
    print(f"backbone: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

    measures = {
        "degree": nx.degree_centrality(g),
        "pagerank": nx.pagerank(g, weight="weight"),
        "betweenness": nx.betweenness_centrality(g, weight="distance"),
        "closeness": nx.closeness_centrality(g, distance="distance"),
    }

    out_csv = ROOT / "data" / "reports" / "centrality.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "label", "type"] + list(measures))
        for nid in g.nodes:
            a = g.nodes[nid]
            w.writerow([nid, a["label"], a["type"]]
                       + [f"{measures[m][nid]:.5f}" for m in measures])
    print(f"wrote {out_csv.relative_to(ROOT)}")

    for m, vals in measures.items():
        top = sorted(vals, key=vals.get, reverse=True)[:10]
        print(f"\ntop-10 by {m}:")
        for nid in top:
            a = g.nodes[nid]
            print(f"  {vals[nid]:.4f}  [{a['type']:<11}] {a['label']}")

    # --- figure: top-12 PageRank and betweenness ----------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing - skipped fig7")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.patch.set_facecolor("white")
    for ax, m, ttl in zip(axes, ("pagerank", "betweenness"),
                          ("PageRank (hub importance)",
                           "Betweenness (gateway/broker role)")):
        vals = measures[m]
        top = sorted(vals, key=vals.get, reverse=True)[:12][::-1]
        labels = [g.nodes[n]["label"][:26] for n in top]
        colors = [TYPE_COLOR[g.nodes[n]["type"]] for n in top]
        ax.barh(range(len(top)), [vals[n] for n in top], height=0.62,
                color=colors)
        ax.set_yticks(range(len(top)), labels, fontsize=8.5)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_title(ttl, fontsize=11.5, color="#0b0b0b")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in TYPE_COLOR.values()]
    fig.legend(handles, TYPE_COLOR.keys(), frameon=False, fontsize=8.5,
               ncol=6, loc="lower center")
    fig.suptitle("Who holds the knowledge map together?", fontsize=13,
                 color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = ROOT / "docs" / "figures" / "fig7_centrality.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
