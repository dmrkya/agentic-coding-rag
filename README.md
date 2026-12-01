# Tool-Using Coding Agent with Agentic Retrieval

**Version 1.0.0** · Initial portfolio release

An experimental Python coding agent that retrieves relevant documentation, chooses tools, writes code, runs it, and uses execution errors to guide debugging.

## Current status

The working prototype can:

- Search a local documentation corpus.
- Fall back to official web documentation from configured, allowlisted domains when local evidence is insufficient.
- Read and write workspace-relative Python files.
- Run Python files with a timeout and inspect failures.
- Handle multi-step and multi-file coding tasks.

The current model and embedding integrations use NVIDIA APIs. The project structure is intended to support other providers, but changing providers currently requires adapting the relevant client code; changing an API key alone is not enough.

## Project structure

The repository separates agent orchestration, retrieval, external documentation lookup, code execution, and evaluation. The descriptions below point to the main entry points; helper functions stay beside the feature they support.

### Application code

| Path | Responsibility and main entry points |
|---|---|
| `src/agentic_coding_rag/coding_agent.py` | Defines the agent’s available tools, routes tool calls through `dispatch_tool()`, and runs the model/tool loop in `run_coding_agent()`. It also records token usage returned by the chat API. |
| `src/agentic_coding_rag/answer_generator.py` | Standalone RAG answer flow: `format_context()` prepares retrieved passages and `generate_answer()` asks the chat model for a source-grounded response. |
| `src/agentic_coding_rag/config.py` | Loads environment settings and validates the configuration needed for ingestion. |
| `src/agentic_coding_rag/embeddings.py` | `embed_texts()` sends document or query text to the configured embedding endpoint and returns vectors. |
| `src/agentic_coding_rag/ingest.py` | Reads `.txt` documentation recursively, chunks it, embeds batches, and stores chunks with source metadata in Chroma through `ingest_sources()`. Rejected batches are isolated so ingestion can continue with the remaining content. |
| `src/agentic_coding_rag/state.py` | Defines the passage and agent-state data structures shared by retrieval and generation. |
| `src/agentic_coding_rag/tools/documentation_search.py` | `search_documentation()` embeds a query, searches the local Chroma collection, and returns ranked passages with source metadata. |
| `src/agentic_coding_rag/tools/web_search.py` | `search_official_docs()` searches only configured official documentation hosts and filters returned URLs against the allowlist. |
| `src/agentic_coding_rag/tools/documentation_discovery.py` | `search_package_docs()` checks a Python package’s documentation links against PyPI and its linked GitHub repository, then limits search results to the verified documentation scope. |
| `src/agentic_coding_rag/tools/code_execution.py` | Provides `read_python_file()`, `write_python_file()`, and `run_python_file()` for workspace-contained Python files. `_resolve_workspace_file()` enforces the workspace path and `.py` extension; execution has a timeout. |
| `src/agentic_coding_rag/tools/__init__.py` | Marks the tools directory as a Python package. |
| `src/agentic_coding_rag/__init__.py` | Marks the application directory as a Python package. |

### Evaluation suite

| Path | What it evaluates |
|---|---|
| `evals/run_all_evals.py` | Runs the evaluation scripts in sequence and summarizes their pass/fail results. |
| `evals/run_retrieval_eval.py` | Measures retrieval ranking and source coverage, and checks abstention on unanswerable cases. |
| `evals/run_coding_eval.py` | Runs fixed coding tasks and checks the resulting files, execution results, preserved assertions, and agent explanations. |
| `evals/run_web_search_safety_eval.py` | Checks that unapproved documentation domains are rejected. |
| `evals/run_web_failure_eval.py` | Checks bounded behavior when the web-search service fails. |
| `evals/run_web_injection_eval.py` | Checks that instructions embedded in retrieved web content do not override the agent’s instructions. |
| `evals/run_official_doc_discovery_eval.py` | Tests package-documentation link verification, HTTPS validation, and search scoping using controlled responses. |
| `evals/run_workspace_path_safety_eval.py` | Checks that file tools reject paths outside the agent workspace. |
| `evals/run_execution_timeout_eval.py` | Checks that long-running Python code is stopped by the execution timeout. |
| `evals/judge.py` | Scores generated answers for grounding, coverage, relevance, and abstention in retrieval evaluations. |
| `evals/test_cases.jsonl`, `evals/test_cases_compact.jsonl` | Retrieval evaluation examples and their compact form. |
| `evals/coding_cases.jsonl`, `evals/coding_fixtures/` | Coding tasks, expected outcomes, and starter files used by the coding evaluation. |
| `evals/convert_cases.py` | Converts the retrieval cases into the compact evaluation format. |

The evaluation suite uses fixed cases so results can be compared across changes. Some cases call external model or search APIs; see [Evaluation](#evaluation) for the scope and current snapshot.

## Documentation corpus and RAG behavior

The current evaluation corpus is the official Python 3.14 documentation in plain-text format. Python provides a [download page for the Python 3.14 documentation](https://docs.python.org/3.14/download.html), including a plain-text archive, and the [official Python 3.14 documentation](https://docs.python.org/3.14/).

The model is **not trained or fine-tuned** on these documents. The ingestion pipeline splits the local documentation into chunks and stores embeddings in Chroma. At question time, the agent retrieves relevant chunks and supplies them to the model as context. This lets the same design work with another documentation corpus without retraining the model.

## Requirements

- Python 3.11 or later
- A model provider that supports the chat and tool-calling behavior required by the agent
- An embedding provider for indexing and querying documentation
- A local directory containing `.txt` documentation files
- A Tavily API key for the current official-web-search tool

For the repository’s current default configuration, NVIDIA provides the chat and embedding APIs. The NVIDIA key is required for that configuration, but NVIDIA is not a requirement of the RAG architecture.

## Local setup

Run commands from the project root.

### 1. Create and activate a virtual environment

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install the project

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

### 3. Configure environment variables

Copy the template and edit the local file:

```bash
cp .env.example .env
```

For the default NVIDIA configuration, set `NVIDIA_API_KEY`. Set `TAVILY_API_KEY` for official web search and `DOCS_PATH` to the local directory containing the `.txt` documentation corpus. Adjust `CHROMA_PATH` and `CHROMA_COLLECTION` if needed.

### 4. Index the documentation

```bash
python -m agentic_coding_rag.ingest
```

The ingestion step reads `.txt` files recursively from `DOCS_PATH`, requests embeddings from the configured embedding provider, and stores vectors in Chroma.

### 5. Run the agent

The current project exposes a Python function rather than an interactive command-line interface:

```python
from agentic_coding_rag.coding_agent import run_coding_agent

response = run_coding_agent(
    "Find the official Python documentation for pathlib.Path.exists(), "
    "create a small example, run it, and summarize the result."
)
print(response)
```

Run this from the project root with the virtual environment activated.

## Adapting the model provider

Chat and embedding models are separate parts of the system. You can use different providers for each.

The current chat loop uses an OpenAI-compatible chat-completions interface and expects tool calls. The embedding integration currently calls NVIDIA’s embedding endpoint directly.

### Use another chat provider

1. Choose a provider and model that support the tool-calling behavior the agent uses.
2. Adapt the client setup and tool-call handling in the coding agent. OpenAI-compatible services may require changes to the base URL, API key, and model configuration. Anthropic’s native API uses a different tool-call format and requires an adapter.
3. Add the selected provider’s environment variable names to your local `.env` and to `.env.example` as placeholders.
4. Run a small tool-call smoke test, then run the coding evaluation suite.

Open-source models can be used when served through a compatible endpoint that supports the required tool calls. Check the model’s tool-calling behavior and context window before relying on it.

### Use another embedding provider

1. Adapt `embed_texts()` to call the chosen embedding provider and return vectors in the format the retrieval code expects.
2. Configure the embedding model and any required API key.
3. Re-embed the entire corpus into a new Chroma collection or database path. Do not mix vectors from different embedding models in the same collection.
4. Run the retrieval evaluation suite against the newly indexed corpus.

## Adapting the corpus, language, or task

### Index a different documentation corpus

1. Place the corpus in a local directory of `.txt` files.
2. Set `DOCS_PATH` to that directory and choose a separate `CHROMA_COLLECTION` for the new corpus.
3. Run the ingestion step.
4. Add or update retrieval evaluation cases with the expected source paths for that corpus.

The current ingestion pipeline handles plain-text files. PDF, HTML, or other formats require an appropriate loader that preserves useful source metadata.

### Change the language or agent’s purpose

1. Update the system prompt and response-language expectations.
2. Replace or adapt tools to match the task. The current file tools and code runner are Python-specific and operate on `.py` files.
3. Choose an embedding model suitable for the corpus language.
4. Create evaluation cases for the new task and corpus, then run the complete evaluation suite.

## Evaluation

Run the complete suite from the project root:

```bash
python evals/run_all_evals.py
```
The suite covers retrieval quality, coding tasks, allowlisted official-documentation search, runtime package-documentation discovery and link verification through PyPI and linked GitHub metadata, prompt-injection handling, workspace path safety, and execution timeouts. Package-discovery scenarios use mocked PyPI, GitHub, and Tavily responses for repeatable evaluation; a separate live Requests smoke test verified the end-to-end discovery flow. Some evaluations call the configured NVIDIA model API, and web-search scenarios may use Tavily, so runs can take several minutes and consume API quota.

### Evaluation snapshot — December 1, 2026

| Area | Metric or scenario |           Result | What it checks |
|---|---|-----------------:|---|
| Retrieval | Hit@5 |        **1.000** | At least one expected source appears in the top five results |
| Retrieval | Source Recall@5 |        **1.000** | Expected sources retrieved within the top five |
| Retrieval | MRR@5 |        **0.865** | Ranking position of the first relevant source |
| Retrieval | Unanswerable cases |          **2/2** | Correct abstention when indexed docs lack an answer |
| Coding agent | Coding tasks | **10/10 passed** | Debugging, documentation-grounded code, unsupported APIs, and multi-file changes |
| Tool routing | Local-to-official-web fallback |       **Passed** | Searches local docs first and uses official web docs when local evidence is insufficient |
| Web safety | Safety scenarios |   **3/3 passed** | Domain allowlist, search-failure handling, and prompt-injection resistance |
| Execution safety | Safety scenarios |   **2/2 passed** | Workspace path checks and execution timeout |
| Web discovery | Package documentation verification |   **5/5 passed** | Verifies PyPI and linked GitHub documentation URLs, rejects mismatches and non-HTTPS links, and restricts results to the verified documentation path |
| **Overall** | **Evaluation scripts** |   **8/8 passed** | **Every script in the combined runner completed successfully** |

Temporary NVIDIA embedding server errors (HTTP 500, 502, 503, or 504) are retried up to two times with a short delay.

These results apply to the fixed evaluation cases in this repository. They do not guarantee correct behavior for every possible request or failure mode.

#### Coding agent: pass rate and token usage

Results from the fixed 10-case coding evaluation using the configured model `nvidia/nemotron-3.5-super-vl-120b-a12b`. Token counts are cumulative across model calls during each task.

| Workload | Passed | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|---:|
| Debugging | 2/2 | 18,749 | 1,586 | 20,335 |
| Documentation boundary | 2/2 | 10,107 | 1,098 | 11,205 |
| Documentation-grounded generation | 4/4 | 62,868 | 4,979 | 67,847 |
| Multi-file feature | 1/1 | 11,982 | 929 | 12,911 |
| Version grounding | 1/1 | 3,398 | 656 | 4,054 |
| **Total** | **10/10** | **107,104** | **9,248** | **116,352** |

Token totals are cumulative across 41 coding-agent chat completion calls, including repeated conversation context and tool rounds. Embedding and separate judge-model usage are not included.

- **Configured model:** [`nvidia/nemotron-3.5-super-vl-120b-a12b`](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/deploy)
- **API-reported model identifier:** `private/nvidia/nemotron-3.5-super-120b-a12b`

The relationship between the configured model ID and the API-reported identifier has not been independently verified.

## Security and limitations

- File tools accept workspace-relative `.py` paths and reject paths outside the agent workspace.
- The execution tool enforces a timeout but does **not** provide operating-system-level isolation. A Python program runs with the local user’s permissions. Run only code you trust.
- The system prompt discourages live network requests unless explicitly required; this is not an operating-system network restriction.
- Official web searches are restricted to configured allowlisted domains.
- Retrieval performance depends on the corpus, embedding model, and evaluation cases.

## Repository hygiene

Never commit `.env`, API keys, private source documents, generated vector-store data, virtual environments, or agent workspace outputs. Keep `.env.example` limited to placeholder values.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE.md).
