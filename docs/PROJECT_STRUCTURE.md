# Project structure

This repository is organized around four responsibilities:

- **Core implementations**: `BPE/`, `MODEL/`, `SFT/`, and `RAG/pipeline/`.
- **Reusable retrieval algorithms**: `RAG/retrieval/`.
- **Experiments and demonstrations**: `RAG/experiments/` and `examples/`.
- **Automated verification**: `tests/unit/` and `tests/integration/`.

## Working rules

1. Keep reusable algorithms free of experiment-specific data loading and printing.
2. Put long-running benchmark scripts under `RAG/experiments/`; do not name them `test_*.py`.
3. Keep API calls, model downloads, and local-file demonstrations under `examples/`.
4. Keep pytest tests deterministic and offline wherever practical.
5. New code should import sparse and dense retrieval primitives from `RAG.retrieval`.
6. Keep `RAG.rag` as a compatibility facade until downstream projects have migrated.

Run the automated suite from the repository root:

```bash
python -m pip install -e ".[dev]"
pytest
```

Chinese BM25 segmentation is optional:

```bash
python -m pip install -e ".[zh]"
```

Benchmark and example scripts are intentionally not part of the default pytest run.
