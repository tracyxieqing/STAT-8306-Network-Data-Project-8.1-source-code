"""Integrity checks for every node/edge CSV in ../data.

Checks:
  1. node IDs are unique across all nodes_*.csv files;
  2. every edge endpoint exists as a node (no dangling references);
  3. weights are numeric; no self-loops;
  4. per-relation edge counts, printed as a summary table.

Exit code 0 = clean, 1 = problems found (so it can gate a pipeline).
"""

import csv
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def load_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def main():
    node_files = sorted(DATA.glob("nodes_*.csv"))
    edge_files = sorted(DATA.glob("edges_*.csv"))
    if not node_files or not edge_files:
        sys.exit(f"no node/edge CSVs found under {DATA}")

    errors = []
    node_ids = {}
    for path in node_files:
        for i, row in enumerate(load_rows(path), start=2):
            nid = next(iter(row.values()))  # ID is always the first column
            if not nid:
                errors.append(f"{path.name}:{i} empty node id")
            elif nid in node_ids:
                errors.append(f"{path.name}:{i} duplicate id {nid} "
                              f"(first seen in {node_ids[nid]})")
            else:
                node_ids[nid] = path.name
    print(f"nodes: {len(node_ids)} across {len(node_files)} files")

    relation_counts = Counter()
    n_edges = 0
    for path in edge_files:
        for i, row in enumerate(load_rows(path), start=2):
            n_edges += 1
            src, dst = row.get("source"), row.get("target")
            rel = row.get("relation", "?")
            relation_counts[rel] += 1
            for end, val in (("source", src), ("target", dst)):
                if val not in node_ids:
                    errors.append(f"{path.name}:{i} dangling {end} {val!r}")
            if src == dst:
                errors.append(f"{path.name}:{i} self-loop on {src}")
            try:
                float(row.get("weight", ""))
            except (TypeError, ValueError):
                errors.append(f"{path.name}:{i} non-numeric weight "
                              f"{row.get('weight')!r}")
    print(f"edges: {n_edges} across {len(edge_files)} files")
    for rel, n in sorted(relation_counts.items()):
        print(f"  {rel:<22} {n}")

    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors[:40]:
            print(" ", e)
        if len(errors) > 40:
            print(f"  ... and {len(errors) - 40} more")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
