# RAG Framework

This module provides the retrieval framework without the private BNNS database. It includes:

- parameter/key-value input supplied by an LLM or an external caller;
- lexical retrieval with BM25 and optional fuzzy term matching;
- a semantic retrieval adapter interface;
- document-level fusion of retrieval evidence using normalized scores.

Private structured records and vector indexes are not included. For a production corpus, implement `SemanticIndex` and provide documents with module text, metadata, and optional parameter fields.

Run the minimal example:

```bash
python RAG/examples/example_rag.py
```
