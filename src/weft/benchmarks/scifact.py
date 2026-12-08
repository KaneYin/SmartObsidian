"""Compare Weft's retrieval pipelines on SciFact (300 claims, 5,183 abstracts).

    python -m weft.benchmarks.scifact

The task is to find the abstracts cited by each scientific claim. Queries are the
SciFact dev claims and relevance is ``cited_doc_ids``, the same construction BEIR uses
for its SciFact test set. Every setting is a Weft default and is fixed before looking at
results: nothing here is tuned on the evaluation claims.

Semantic search alone is the baseline. The primary comparison is hybrid vs. semantic on
nDCG@10; everything else is secondary.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from weft.agent import _bm25_ranking, _hit_key
from weft.bm25 import BM25Index
from weft.embeddings import Embedder, SentenceTransformerEmbedder
from weft.fusion import reciprocal_rank_fusion
from weft.rerank import CrossEncoderReranker, Reranker
from weft.retrieval_config import preset_for
from weft.store import VectorStore

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DEPTH = 100  # candidates taken from each retriever before fusion
TOP = 10


def load_scifact(archive: Path) -> tuple[list[dict], list[dict]]:
    """Return (corpus, claims), reading only the two members needed, in memory."""
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading SciFact to {archive} ...", flush=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        archive.write_bytes(data)
    rows: dict[str, list[dict]] = {}
    with tarfile.open(archive) as tar:
        for name in ("corpus.jsonl", "claims_dev.jsonl"):
            member = next(m for m in tar.getmembers()
                          if m.isfile() and m.name.split("/")[-1] == name)
            text = io.TextIOWrapper(tar.extractfile(member), encoding="utf-8")
            rows[name] = [json.loads(line) for line in text if line.strip()]
    return rows["corpus.jsonl"], rows["claims_dev.jsonl"]


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    """Per-query metrics at 10 with binary relevance."""
    gains = [1.0 if d in relevant else 0.0 for d in ranked[:TOP]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), TOP)))
    first = next((i for i, g in enumerate(gains) if g), None)
    return {
        "ndcg@10": float(dcg / ideal),
        "recall@10": sum(gains) / len(relevant),
        "top1": gains[0] if gains else 0.0,
        "mrr@10": 0.0 if first is None else 1 / (first + 1),
    }


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> list[float]:
    """95% bootstrap interval for mean(b - a), resampling queries."""
    diff = b - a
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def evaluate(corpus: list[dict], claims: list[dict], embedder: Embedder,
             reranker: Reranker | None) -> dict:
    ids = [str(d["doc_id"]) for d in corpus]
    texts = [f"{d['title']} {' '.join(d['abstract'])}" for d in corpus]
    known = set(ids)
    queries = [(c["claim"], {str(i) for i in c["cited_doc_ids"]} & known) for c in claims]
    queries = [(q, rel) for q, rel in queries if rel]

    print(f"Embedding {len(texts)} abstracts ...", flush=True)
    store = VectorStore(dim=embedder.dim)
    store.add_batch(embedder.embed(texts), [
        {"rel_path": i, "ordinal": 0, "heading": "", "text": t} for i, t in zip(ids, texts)
    ])
    bm25 = BM25Index.build(texts)
    vectors = embedder.embed([q for q, _ in queries])
    pool = preset_for("best").rerank_pool

    per_query: dict[str, list[dict]] = {}
    for n, ((query, relevant), vector) in enumerate(zip(queries, vectors), 1):
        semantic = store.search(vector, k=DEPTH)
        keyword = _bm25_ranking(bm25, query, store, DEPTH)
        hybrid = reciprocal_rank_fusion([semantic, keyword], key=_hit_key)
        rankings = {"semantic": semantic, "keyword": keyword, "hybrid": hybrid}
        if reranker is not None:
            rankings["semantic+rerank"] = reranker.rerank(query, semantic[:pool], TOP)
            rankings["hybrid+rerank"] = reranker.rerank(query, hybrid[:pool], TOP)
        for name, hits in rankings.items():
            ranked = [h.metadata["rel_path"] for h in hits[:TOP]]
            per_query.setdefault(name, []).append(score(ranked, relevant))
        if n % 50 == 0:
            print(f"  {n}/{len(queries)} claims", flush=True)

    results: dict[str, dict] = {}
    for name, rows in per_query.items():
        entry: dict = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        if name != "semantic":
            entry["vs_semantic_95ci"] = {
                m: paired_ci(np.array([r[m] for r in per_query["semantic"]]),
                             np.array([r[m] for r in rows]))
                for m in rows[0]
            }
        results[name] = entry
    return {"claims": len(queries), "documents": len(corpus), "depth": DEPTH,
            "rerank_pool": pool, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path(".weft/scifact.tar.gz"))
    parser.add_argument("--output", type=Path, default=Path(".weft/scifact-results.json"))
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    start = time.time()
    corpus, claims = load_scifact(args.data)
    report = evaluate(corpus, claims, SentenceTransformerEmbedder(),
                      None if args.no_rerank else CrossEncoderReranker())
    report["seconds"] = round(time.time() - start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSciFact: {report['claims']} claims, {report['documents']} abstracts")
    print(f"{'':18}{'nDCG@10':>9}{'Recall@10':>11}{'Top-1':>8}{'MRR@10':>9}   nDCG vs semantic (95% CI)")
    for name, r in report["results"].items():
        line = f"{name:18}{r['ndcg@10']:9.3f}{r['recall@10']:11.3f}{r['top1']:8.3f}{r['mrr@10']:9.3f}"
        if "vs_semantic_95ci" in r:
            low, high = r["vs_semantic_95ci"]["ndcg@10"]
            gain = r["ndcg@10"] - report["results"]["semantic"]["ndcg@10"]
            line += f"   {gain:+.3f} ({low:+.3f}, {high:+.3f})"
        print(line)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
