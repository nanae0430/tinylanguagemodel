"""Deterministic QA45 grader for citation IDs and explicit abstention flags.

This checks metadata consistency only. It is not a semantic faithfulness judge.
"""
import argparse
import json
from pathlib import Path

from config.paths import QA45_DATA_DIR, QA45_EVALUATION_DIR


def read_jsonl(path: Path, id_key: str = "id") -> dict:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc

    ids = [row.get(id_key) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: repeated {id_key}")
    if any(value is None for value in ids):
        raise ValueError(f"{path}: missing {id_key}")
    return {row[id_key]: row for row in rows}


def grade(gold_path: Path, corpus_path: Path, predictions_path: Path):
    gold = read_jsonl(gold_path)
    corpus = read_jsonl(corpus_path, id_key="chunk_id")
    predictions = read_jsonl(predictions_path)

    extra = set(predictions) - set(gold)
    if extra:
        raise ValueError("Unknown question IDs: " + ", ".join(sorted(extra)))
    missing = set(gold) - set(predictions)

    total = len(gold)
    answerable_count = sum(bool(item["answerable"]) for item in gold.values())
    unanswerable_count = total - answerable_count
    abstention_correct = 0
    false_answer = 0
    under_answer = 0
    citation_tp = citation_fp = citation_fn = 0
    exact_citations = 0
    invalid_refs = []
    empty_answers = []
    details = []

    for question_id, gold_item in gold.items():
        prediction = predictions.get(question_id, {})
        predicted_abstention = prediction.get("abstained")
        correct_abstention = (
            predicted_abstention == (not gold_item["answerable"])
            if isinstance(predicted_abstention, bool)
            else False
        )
        abstention_correct += int(correct_abstention)

        if not gold_item["answerable"] and predicted_abstention is False:
            false_answer += 1
        if gold_item["answerable"] and predicted_abstention is True:
            under_answer += 1

        citations = prediction.get("citations", [])
        if not isinstance(citations, list) or not all(
            isinstance(item, str) for item in citations
        ):
            raise ValueError(f"{question_id}: citations must be an array of strings")

        predicted_refs = set(citations)
        expected_refs = set(gold_item["gold_citations"])
        invalid = predicted_refs - set(corpus)
        if invalid:
            invalid_refs.append((question_id, sorted(invalid)))

        citation_tp += len(predicted_refs & expected_refs)
        citation_fp += len(predicted_refs - expected_refs)
        citation_fn += len(expected_refs - predicted_refs)
        exact_citations += int(predicted_refs == expected_refs and question_id in predictions)

        if not str(prediction.get("answer", "")).strip():
            empty_answers.append(question_id)

        details.append(
            {
                "id": question_id,
                "gold_type": gold_item["type"],
                "correct_abstention": correct_abstention,
                "citation_exact": predicted_refs == expected_refs,
                "citations_predicted": sorted(predicted_refs),
                "citations_gold": sorted(expected_refs),
                "missing_prediction": question_id in missing,
            }
        )

    precision = citation_tp / (citation_tp + citation_fp) if citation_tp + citation_fp else 0.0
    recall = citation_tp / (citation_tp + citation_fn) if citation_tp + citation_fn else 0.0
    result = {
        "n_questions": total,
        "n_answerable": answerable_count,
        "n_unanswerable": unanswerable_count,
        "n_predictions": len(predictions),
        "missing_predictions": sorted(missing),
        "abstention_accuracy": round(abstention_correct / total, 4) if total else 0.0,
        "over_answer_rate_on_unanswerable": round(false_answer / unanswerable_count, 4) if unanswerable_count else 0.0,
        "under_answer_rate_on_answerable": round(under_answer / answerable_count, 4) if answerable_count else 0.0,
        "citation_precision_micro": round(precision, 4),
        "citation_recall_micro": round(recall, 4),
        "citation_f1_micro": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "citation_exact_match_accuracy": round(exact_citations / total, 4) if total else 0.0,
        "invalid_citation_ids": invalid_refs,
        "empty_answers": empty_answers,
        "IMPORTANT": (
            "This checks IDs, citation alignment, and explicit abstention flags only. "
            "It does not evaluate factual correctness, semantic entailment, or whether "
            "cited text supports each claim."
        ),
    }
    return result, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "predictions",
        nargs="?",
        type=Path,
        default=QA45_EVALUATION_DIR / "predictions.jsonl",
    )
    parser.add_argument("--gold", type=Path, default=QA45_DATA_DIR / "qa_eval_45_gold.jsonl")
    parser.add_argument("--corpus", type=Path, default=QA45_DATA_DIR / "knowledge_base.jsonl")
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()

    result, details = grade(args.gold, args.corpus, args.predictions)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as file:
            for row in details:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
