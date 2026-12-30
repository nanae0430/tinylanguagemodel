"""Offline tests for the reproducible SciFact dataset builder."""
import json
from pathlib import Path
from zipfile import ZipFile

from RAG.scripts import build_scifact_dataset as build_dataset
from RAG.evaluation import RetrievalDataset, metrics


def test_build_dataset_mini_and_full(tmp_path: Path):
    source = tmp_path / "fixture.zip"
    corpus = [
        {"_id": str(i), "title": f"Title {i}", "text": f"Scientific abstract {i}"}
        for i in range(20)
    ]
    queries = [{"_id": str(i), "text": f"Claim {i}"} for i in range(10)]
    qrels = "query-id\tcorpus-id\tscore\n" + "".join(
        f"{i}\t{i}\t1\n" for i in range(10)
    )

    with ZipFile(source, "w") as archive:
        archive.writestr(
            "scifact/corpus.jsonl",
            "\n".join(json.dumps(row) for row in corpus),
        )
        archive.writestr(
            "scifact/queries.jsonl",
            "\n".join(json.dumps(row) for row in queries),
        )
        archive.writestr("scifact/qrels/test.tsv", qrels)

    destination = tmp_path / "output"
    build_dataset.build(
        source,
        destination,
        num_docs=12,
        num_queries=6,
        dev_queries=2,
        seed=39,
        include_full=True,
    )

    mini = RetrievalDataset(str(destination / "mini"), split="all")
    full = RetrievalDataset(str(destination / "full"), split="all")

    assert len(mini.docs) == 12
    assert len(mini.queries) == 6
    assert len(mini.gold_sets) == 6
    assert all(len(gold) == 1 for gold in mini.gold_sets)
    assert len(full.docs) == 20
    assert len(full.queries) == 10

    rankings = [[next(iter(gold))] for gold in mini.gold_sets]
    result = metrics(rankings, mini.gold_sets, ks=(1, 3))
    assert result["Recall@1"] == 1
    assert result["Hit@1"] == 1
    assert result["MRR@1"] == 1
