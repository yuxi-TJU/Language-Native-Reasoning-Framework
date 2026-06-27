# EAR Framework

EAR denotes experience-augmented reasoning. The workflow iteratively distills literature evidence into a reusable process guideline, which can then support synthesis-planning queries.

This public version includes:

- prompt templates;
- iterative generation logic;
- a provider interface for literature evidence;
- file-based sample fixtures.

Private literature data, generated guidelines, experimental protocols, audit outputs, and evaluation tables are not included.

Preview the rendered prompt without calling an LLM:

```bash
python EAR/examples/example_ear_preview.py
```
