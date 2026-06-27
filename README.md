# Language Native Reasoning Framework

This repository provides the framework code for two language-native workflows for AI-assisted materials synthesis planning:

- `RAG/`: hybrid retrieval over lightly structured synthesis knowledge.
- `EAR/`: experience-augmented reasoning for iterative distillation of literature evidence into reusable process experience.

Private literature databases, experiment records, generated outputs, vector indexes, and benchmark result files are not included. The repository contains minimal sample records only for execution checks and interface illustration.

## Structure

```text
RAG/
  rag_framework/       # lexical, semantic, parameter-aware retrieval orchestration
  examples/            # minimal retrieval example
EAR/
  ear_framework/       # iterative experience generation and query workflow
  prompts/             # reusable prompt templates
  examples/            # prompt rendering example
```

## Basic Usage

```bash
pip install -r requirements.txt
python RAG/examples/example_rag.py
python EAR/examples/example_ear_preview.py
```

LLM-backed EAR generation requires:

```bash
set OPENAI_API_KEY=your_key
set OPENAI_BASE_URL=https://api.openai.com/v1
```

The included examples do not call a remote model by default.
