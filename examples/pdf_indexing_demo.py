"""Build a RAG index from a local PDF file."""
import argparse
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from RAG.pipeline.index_builder import build_index
from config.paths import PDF_INDEX_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to the PDF to index")
    parser.add_argument("--index-dir", type=Path, default=PDF_INDEX_DIR)
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF file does not exist: {args.pdf}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.embedding_model, device=device)
    build_index(args.pdf, args.index_dir, model)
    print(f"Index created at: {args.index_dir.resolve()}")


if __name__ == "__main__":
    main()
