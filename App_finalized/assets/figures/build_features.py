"""Build node feature vectors for every node in the knowledge map.

Mirrors the reference paper's approach (Abboud & Ceylan 2021: node features
= embeddings of each entity's intro text): each node's textual columns are
concatenated and embedded. Three backends, best available wins:

  1. sentence-transformers (all-MiniLM-L6-v2, 384-d)  - best quality
  2. scikit-learn TF-IDF + TruncatedSVD (--dims, default 128)
  3. stdlib hashing TF-IDF (--dims buckets)            - always works

Output: data/features.csv  (node_id, f0, f1, ... fN) - loads straight into
pandas / PyTorch Geometric. The backend used is printed and also written to
data/features_meta.txt so tracy knows what she is training on.

Usage: python3 scripts/build_features.py [--dims 128]
"""

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

# columns that carry no semantic text (IDs, bookkeeping, numbers)
SKIP_COLS = re.compile(
    r"source|row|credit|level|kind|weight|n_skills|code|job_id|prereq_depth",
    re.IGNORECASE)


def collect_node_texts():
    """node_id -> concatenated text from every nodes_*.csv."""
    texts = {}
    for path in sorted(DATA.glob("nodes_*.csv")):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                cols = list(row.items())
                nid = cols[0][1]
                parts = [v for k, v in cols[1:]
                         if v and not SKIP_COLS.search(k)]
                texts[nid] = " ".join(parts)
    return texts


def tokenize(text):
    return re.findall(r"[a-z][a-z0-9+#-]{1,}", text.lower())


# --- backend 1: sentence-transformers ---------------------------------
def embed_st(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    ids = list(texts)
    vecs = model.encode([texts[i] for i in ids], batch_size=64,
                        show_progress_bar=True, normalize_embeddings=True)
    return ids, [list(map(float, v)) for v in vecs], "sentence-transformers/all-MiniLM-L6-v2 (384d)"


# --- backend 2: sklearn TF-IDF + SVD -----------------------------------
def embed_sklearn(texts, dims):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = list(texts)
    tfidf = TfidfVectorizer(max_features=20000, sublinear_tf=True,
                            token_pattern=r"[a-zA-Z][a-zA-Z0-9+#-]+")
    X = tfidf.fit_transform(texts[i] for i in ids)
    dims = min(dims, X.shape[1] - 1)
    vecs = TruncatedSVD(n_components=dims, random_state=0).fit_transform(X)
    return ids, [list(map(float, v)) for v in vecs], f"sklearn TF-IDF+SVD ({dims}d)"


# --- backend 3: stdlib hashing TF-IDF ----------------------------------
def embed_hashing(texts, dims):
    ids = list(texts)
    df = Counter()
    toks_by_id = {}
    for nid in ids:
        toks = tokenize(texts[nid])
        toks_by_id[nid] = toks
        df.update(set(toks))
    n = len(ids)
    vecs = []
    for nid in ids:
        vec = [0.0] * dims
        for tok, c in Counter(toks_by_id[nid]).items():
            w = (1 + math.log(c)) * math.log(n / (1 + df[tok]))
            vec[hash(tok) % dims] += w
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vecs.append([x / norm for x in vec])
    return ids, vecs, f"stdlib hashing TF-IDF ({dims}d)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, default=128,
                    help="dimensions for the TF-IDF backends (default 128)")
    args = ap.parse_args()

    texts = collect_node_texts()
    print(f"collected text for {len(texts)} nodes")
    empty = sum(1 for t in texts.values() if not t.strip())
    if empty:
        print(f"  ! {empty} nodes have no text (external course stubs etc.)")

    for backend in (lambda: embed_st(texts),
                    lambda: embed_sklearn(texts, args.dims),
                    lambda: embed_hashing(texts, args.dims)):
        try:
            ids, vecs, label = backend()
            break
        except ImportError:
            continue
    print(f"backend: {label}")

    out = DATA / "features.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node_id"] + [f"f{i}" for i in range(len(vecs[0]))])
        for nid, vec in zip(ids, vecs):
            w.writerow([nid] + [f"{x:.6f}" for x in vec])
    (DATA / "features_meta.txt").write_text(
        f"backend: {label}\nnodes: {len(ids)}\ndims: {len(vecs[0])}\n")
    print(f"wrote {out.name}: {len(ids)} nodes x {len(vecs[0])} dims")


if __name__ == "__main__":
    main()
