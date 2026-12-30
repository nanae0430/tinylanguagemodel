# Examples

These scripts are intentionally manual examples, not pytest tests.

Run commands from the repository root:

- `python -m examples.llm_api_demo`: call the configured OpenAI-compatible API.
- `python -m examples.rag_query_demo`: query an existing local RAG index.
- `python -m examples.rag_pipeline_smoke`: exercise the RAG pipeline against the small fixture corpus.
- `python -m examples.pdf_indexing_demo path/to/file.pdf`: build an index from a PDF.

Some examples require local models, an existing index, or a `.env` file.
