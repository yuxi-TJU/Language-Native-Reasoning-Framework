# EAR

This directory contains the sanitized framework code from the original `exp_enhance` experience-augmented reasoning workflow. The main execution logic is preserved:

- `exp_enhance/generation.py`: iterative literature-to-experience generation and guideline-based query answering.
- `exp_enhance/backend.py`: FastAPI backend and web interface for configuration, prompt editing, generation, and querying.
- `exp_enhance/prompt/`: prompt templates used by the iterative EAR workflow.
- `exp_enhance/templates/` and `exp_enhance/static/`: frontend assets for the backend service.
- `exp_enhance/judge.py` and `exp_enhance/query.py`: auxiliary review/query utilities from the original workflow.

Private literature data, selected document lists, generated guidelines, protocol outputs, logs, and evaluation artifacts are not included.

## Workflow

The EAR workflow is implemented around two classes in `exp_enhance/generation.py`:

1. `IterativeGenerator`
   - loads a document-id list from `GeneratorConfig.docs_id_file`;
   - retrieves preparation-oriented literature content through `rall.agent.chunk.KnowledgeSegment`;
   - renders the iterative prompt from `exp_enhance/prompt/`;
   - calls an OpenAI-compatible chat-completion endpoint;
   - stores each generated experience guideline under `log/<project_name>/`.

2. `QueryAnswer`
   - loads the latest generated guideline from `log/<project_name>/`;
   - renders `prompt-query.txt`;
   - answers downstream planning questions using the distilled experience.

The backend in `exp_enhance/backend.py` exposes these classes through a small web interface. It does not implement a separate reasoning algorithm; it is a service wrapper over the same `generation.py` workflow.

## Required Runtime State

The EAR workflow expects:

- an OpenAI-compatible API endpoint;
- the original `rall` knowledge access layer or an equivalent implementation exposing `set_connection`, `KnowledgeSegment`, and `KnowledgeID`;
- a populated literature database;
- a document-id selection file matching the structure shown in `examples/judge_decisions.example.json`.

These assets are intentionally not bundled. If they are absent, import or runtime errors around `rall`, database connection, or missing document ids are expected.

## Configuration

Runtime configuration is read from `exp_enhance/generator_config.json` by `GeneratorConfig.load_config()`.

| Field | Meaning |
| --- | --- |
| `batch_size` | Number of documents processed in one iteration. |
| `total_docs` | Maximum number of selected documents used for experience distillation. |
| `epochs` | Number of complete passes over the selected document list. |
| `model` | Chat-completion model name passed to the OpenAI-compatible client. |
| `temperature` | Sampling temperature for generation. |
| `project_name` | Output directory name under `log/`. |
| `docs_id_file` | JSON file containing a `kept_docs` list. |
| `is_blank` | If true, runs the baseline path without literature content. |

API credentials are read from standard environment variables:

```bash
set OPENAI_API_KEY=your_key
set OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run Backend And Frontend

From `EAR/exp_enhance`:

```bash
python backend.py
```

The FastAPI service starts on port `8000` and serves the frontend from `/`.

Equivalent explicit command:

```bash
uvicorn backend:app --host 0.0.0.0 --port 8000
```

The main backend routes are:

| Route | Purpose |
| --- | --- |
| `GET /` | Serve the frontend. |
| `GET /api/config` | Return the current `GeneratorConfig`. |
| `POST /api/config` | Update generation configuration. |
| `GET /api/prompt/{template_name}` | Read a prompt template or render a preview. |
| `POST /api/prompt` | Update a prompt template. |
| `POST /api/generation/start` | Start iterative experience generation in the background. |
| `GET /api/generation/progress` | Inspect generation progress. |
| `GET /api/generation/list` | List generated guideline cache files. |
| `POST /api/query` | Answer a planning query using the latest guideline. |

## Run Iterative Generation Programmatically

The backend calls the same classes exposed in `generation.py`. A minimal programmatic entry is:

```python
from openai import OpenAI
from generation import GeneratorConfig, IterativeGenerator

config = GeneratorConfig.load_config()
client = OpenAI()
generator = IterativeGenerator(client, config)
generator.process_iteration(epoch=0, iteration=0)
generator.close()
```

This path requires the private database and knowledge layer described above.

## Prompt Files

The prompt files are part of the framework and are included for review:

| File | Role |
| --- | --- |
| `prompt-role.txt` | System role for generation and query answering. |
| `prompt-domain.txt` | Domain-specific objective for BNNS ball-milling experience. |
| `prompt-template.txt` | Target structure of the distilled experience guideline. |
| `prompt-how_to_update.txt` | Instruction for updating an existing guideline with new literature. |
| `prompt-iter.txt` | Main iterative literature-to-experience prompt. |
| `prompt-iter-preview.txt` | Backend preview template for displaying the iterative prompt; not used as a separate generation prompt. |
| `prompt-query.txt` | Query-answering prompt using the latest guideline. |

## Excluded Artifacts

The following are excluded from this public release:

- literature databases and structured source documents;
- `label_results/` document-selection outputs;
- `log/` generated experience guidelines and query outputs;
- protocol generation outputs and evaluation artifacts;
- publication figures and tables.

This repository is therefore suitable for reviewing the EAR framework and prompt logic, but not for reproducing the paper's private data-backed generations without the corresponding database and selected document lists.
