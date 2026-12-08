import io
import json
import tarfile

import numpy as np
import pytest

from weft.benchmarks.scifact import evaluate, load_scifact, paired_ci, score
from weft.embeddings import FakeEmbedder
from weft.rerank import FakeReranker

CORPUS = [
    {"doc_id": 1, "title": "Aspirin", "abstract": ["Aspirin lowers fever."]},
    {"doc_id": 2, "title": "Insulin", "abstract": ["Insulin regulates glucose."]},
    {"doc_id": 3, "title": "Vitamin D", "abstract": ["Vitamin D aids bone growth."]},
]
CLAIMS = [
    {"id": 1, "claim": "aspirin fever", "cited_doc_ids": [1]},
    {"id": 2, "claim": "insulin glucose", "cited_doc_ids": [2]},
    {"id": 3, "claim": "no known document", "cited_doc_ids": [99]},
]


def test_score_perfect_miss_and_second_place():
    assert score(["a", "b"], {"a"}) == {"ndcg@10": 1.0, "recall@10": 1.0, "top1": 1.0, "mrr@10": 1.0}
    assert score(["b"], {"a"}) == {"ndcg@10": 0.0, "recall@10": 0.0, "top1": 0.0, "mrr@10": 0.0}
    s = score(["b", "a"], {"a"})
    assert s["ndcg@10"] == pytest.approx(1 / np.log2(3))
    assert (s["recall@10"], s["top1"], s["mrr@10"]) == (1.0, 0.0, 0.5)


def test_score_two_relevant_one_found():
    s = score(["a", "x"], {"a", "b"})
    assert s["recall@10"] == 0.5
    assert s["ndcg@10"] == pytest.approx(1 / (1 + 1 / np.log2(3)))


def test_paired_ci_of_constant_gain():
    assert paired_ci(np.zeros(20), np.full(20, 0.1)) == pytest.approx([0.1, 0.1])


def test_load_reads_needed_members_from_local_archive(tmp_path):
    path = tmp_path / "data.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, rows in (("data/corpus.jsonl", CORPUS), ("data/claims_dev.jsonl", CLAIMS)):
            blob = "\n".join(json.dumps(r) for r in rows).encode()
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    assert load_scifact(path) == (CORPUS, CLAIMS)


def test_evaluate_drops_claims_without_documents_and_keyword_finds_matches():
    report = evaluate(CORPUS, CLAIMS, FakeEmbedder(), FakeReranker())
    assert (report["claims"], report["documents"]) == (2, 3)
    assert report["results"]["keyword"]["top1"] == 1.0
    assert report["results"]["hybrid+rerank"]["top1"] == 1.0
    assert "vs_semantic_95ci" not in report["results"]["semantic"]
