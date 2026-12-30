# Project structure

The repository separates implementation code, datasets, and generated runtime artifacts.

## Top-level responsibilities

- `BPE/`: tokenizer implementations and tokenizer-training entry point.
- `MODEL/`: Transformer implementation, pretraining, generation, and benchmarks.
- `SFT/`: supervised fine-tuning and LoRA experiments.
- `RAG/pipeline/`: reusable document loading, chunking, embedding, retrieval, reranking, generation, and citation pipeline.
- `RAG/retrieval/`: reusable BM25, dense similarity, and rank-fusion algorithms.
- `RAG/experiments/`: benchmark-specific and exploratory RAG scripts.
- `RAG/scripts/`: command-line data preparation utilities.
- `data/raw/`: original source datasets.
- `data/processed/`: derived datasets and encoded training data.
- `artifacts/tokenizers/`: trained tokenizer model and vocabulary files.
- `artifacts/checkpoints/`: pretraining and SFT checkpoints.
- `artifacts/indexes/`: generated Dense/BM25 indexes.
- `artifacts/evaluations/`: predictions and evaluation outputs.
- `config/paths.py`: canonical absolute paths rooted at the repository directory.
- `tests/`: automated unit and integration tests.
- `examples/`: manually run demonstrations.

## Path rules

1. Never build project paths from the process working directory. Import constants from `config.paths`.
2. Keep Python implementation under the corresponding source package.
3. Keep source datasets under `data/raw/`; keep derived datasets under `data/processed/`.
4. Keep checkpoints, embeddings, indexes, and predictions under `artifacts/`.
5. Do not commit API credentials, checkpoints, generated indexes, or private/local benchmark data.
6. Run package modules from the repository root with `python -m package.module`.
7. Keep reusable evaluation APIs in `RAG/evaluation.py`; keep dataset preparation commands in `RAG/scripts/`.
8. Put benchmark-specific logic under `RAG/experiments/<benchmark>/`.

## Tests

Install development dependencies and run:

```powershell
python -m pip install -e ".[dev]"
pytest
```

Chinese BM25 tokenization is optional:

```powershell
python -m pip install -e ".[zh]"
```

## Local data migration

Large/local files are intentionally not downloaded with the repository. The canonical destinations are declared in `config/paths.py`; see the project README and `docs/QA45.md` for benchmark-specific setup.
