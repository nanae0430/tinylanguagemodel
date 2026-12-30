"""Generate QA45 answers with retrieval citations and evaluate refusal metadata."""
import csv
import json
import re

from dotenv import dotenv_values
from openai import OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer

from config.paths import (
    PROJECT_ROOT,
    QA45_DATA_DIR,
    QA45_EVALUATION_DIR,
    QA45_INDEX_DIR,
)
from RAG.pipeline.generator import generate_answer
from RAG.pipeline.prompt_builder import DEFAULT_INSTRUCTIONS, build_prompt
from RAG.pipeline.query_pipeline import retrieve
from RAG.pipeline.storage import load_bm25_index, load_index


def answer_one_question(
    query,
    embeddings,
    chunks,
    bm25_index,
    embedding_model: SentenceTransformer,
    reranker_model: CrossEncoder,
    client: OpenAI,
    llm_model: str,
):
    results = retrieve(
        query["question"],
        embeddings,
        chunks,
        bm25_index,
        embedding_model,
        reranker_model,
        retrieval_k=20,
        final_k=5,
    )
    prompt = build_prompt(
        query["question"],
        results,
        instruction=DEFAULT_INSTRUCTIONS
        + """\n6. If the provided evidence is insufficient to answer the question,
explicitly abstain. Do not cite irrelevant evidence.""",
    )
    answer = generate_answer(prompt, client, llm_model)

    print(f"{query['id']}\t{query['question']}\n\nanswer:{answer}\n")
    for rank, (chunk, score) in enumerate(results, start=1):
        print(f"[{rank}]\tChunk ID: {chunk.chunk_id}\tScore: {score:.4f}")
    return answer, results


def load_answerable_ids() -> set[str]:
    answerable_ids: set[str] = set()
    with (QA45_DATA_DIR / "qrels.tsv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if int(row["relevance"]) > 0:
                answerable_ids.add(row["query_id"])
    return answerable_ids


def main() -> None:
    embeddings, chunks = load_index(str(QA45_INDEX_DIR))
    bm25_index = load_bm25_index(str(QA45_INDEX_DIR))
    embedding_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    config = dotenv_values(PROJECT_ROOT / ".env")
    api_key = config.get("DEEPSEEK_API_KEY")
    base_url = config.get("DEEPSEEK_BASE_URL")
    llm_model = config.get("DEEPSEEK_MODEL") or "deepseek-flash"
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY in .env")
    client = OpenAI(api_key=api_key, base_url=base_url or "https://api.deepseek.com")

    questions_path = QA45_DATA_DIR / "qa_eval_45_questions.jsonl"
    with questions_path.open("r", encoding="utf-8-sig") as file:
        questions = [json.loads(line) for line in file if line.strip()]

    predictions = []
    for query in questions:
        answer, results = answer_one_question(
            query,
            embeddings,
            chunks,
            bm25_index,
            embedding_model,
            reranker_model,
            client,
            llm_model,
        )
        answer_text = re.sub(r"\[\d+\]", "", answer).strip()
        abstained = answer_text.startswith(
            (
                "我不知道",
                "无法确定",
                "无法从",
                "不能确定",
                "资料不足",
                "提供的上下文不足",
            )
        )
        citation_numbers = re.findall(r"\[(\d+)\]", answer)
        citations = [
            results[int(number) - 1][0].chunk_id
            for number in citation_numbers
            if 1 <= int(number) <= len(results)
        ]
        predictions.append(
            {
                "id": query["id"],
                "question": query["question"],
                "answer": answer,
                "abstained": abstained,
                "citations": citations,
                "retrieval_ids": [chunk.chunk_id for chunk, _ in results],
            }
        )

    QA45_EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    output_path = QA45_EVALUATION_DIR / "predictions.jsonl"
    with output_path.open("w", encoding="utf-8") as file:
        for item in predictions:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    answerable_ids = load_answerable_ids()
    stats = {
        "correct_refusal": 0,
        "false_refusal": 0,
        "missed_refusal": 0,
        "answered": 0,
    }
    for item in predictions:
        gold_abstained = item["id"] not in answerable_ids
        if item["abstained"] and gold_abstained:
            stats["correct_refusal"] += 1
        elif item["abstained"] and not gold_abstained:
            stats["false_refusal"] += 1
        elif not item["abstained"] and gold_abstained:
            stats["missed_refusal"] += 1
        else:
            stats["answered"] += 1

    print("Refusal statistics:", stats)
    print("Predictions saved to:", output_path)


def test_refusal() -> None:
    answerable_ids = load_answerable_ids()
    predictions_path = QA45_EVALUATION_DIR / "predictions.jsonl"
    with predictions_path.open("r", encoding="utf-8-sig") as file:
        predictions = [json.loads(line) for line in file if line.strip()]

    stats = {
        "correct_refusal": 0,
        "false_refusal": 0,
        "missed_refusal": 0,
        "answered": 0,
    }
    for item in predictions:
        gold_abstained = item["id"] not in answerable_ids
        if item["abstained"] and gold_abstained:
            stats["correct_refusal"] += 1
        elif item["abstained"] and not gold_abstained:
            stats["false_refusal"] += 1
        elif not item["abstained"] and gold_abstained:
            stats["missed_refusal"] += 1
        else:
            stats["answered"] += 1
    print(stats)


if __name__ == "__main__":
    main()
