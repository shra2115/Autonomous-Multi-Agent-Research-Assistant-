# Autonomous Multi-Agent Research Assistant

A multi-agent AI system where specialized agents collaborate to gather information,
verify facts against retrieved evidence, and generate cited research reports — built
with **LangChain**, **Retrieval-Augmented Generation (RAG)**, and a local **vector
database (Chroma)**.

**Runs entirely for free, with no API keys.** The LLM is a local model served by
[Ollama](https://ollama.com), and embeddings use a local sentence-transformers model —
nothing to sign up for, no usage costs, no cloud account required. (Hosted providers
like Anthropic or OpenAI are supported as an optional override if you'd rather use one.)

Give it a topic. It plans search queries, scrapes and indexes the web, retrieves the
most relevant passages via semantic search, fact-checks the claims it finds against
that evidence, and writes a structured markdown report with confidence scores and
citations — with no manual step in between.

```
$ python main.py "What are the latest developments in solid-state batteries?"
```

## How it works

Three specialized agents pass a shared state object through a sequential pipeline:

```mermaid
flowchart LR
    T[Topic] --> R[Researcher Agent]
    R -->|sub-queries| WS[Web Search]
    WS -->|raw pages| RAG[(Chunk + Embed +\nVector Store)]
    RAG -->|semantic retrieval| R
    R -->|candidate claims| FC[Fact-Checker Agent]
    FC -->|targeted retrieval| RAG
    FC -->|verified claims\n+ confidence scores| W[Writer Agent]
    W -->|markdown report| OUT[/reports/*.md/]
```

| Agent | Responsibility |
|---|---|
| **Researcher** | Breaks the topic into focused sub-queries, searches the web, scrapes pages, chunks and embeds them into a vector store, retrieves the most relevant passages, and extracts discrete factual claims from them. |
| **Fact-Checker** | Independently re-retrieves evidence for *each individual claim*, checks how many distinct source domains corroborate it, and asks the LLM to assign a verdict (`supported` / `partially_supported` / `unverified` / `contradicted`) and confidence score grounded strictly in the retrieved text. |
| **Writer** | Synthesizes only the verified claims into a structured report: executive summary, key findings with citations and confidence scores, a dedicated "uncertainty" section for weak claims, and a deduplicated source list. |

This separation matters: the Researcher is optimized for *recall* (cast a wide net),
while the Fact-Checker is optimized for *precision* (don't let unverified claims into
the final report without a flag). The Writer never has to decide what's true — that
decision was already made and recorded in the pipeline state.

## Why RAG instead of just asking the LLM

Rather than relying on the model's training data (which goes stale and can't cite
sources), every claim in the final report is grounded in text actually retrieved from
freshly scraped web pages for that specific research session:

- Pages are chunked (`RecursiveCharacterTextSplitter`) and embedded with a free, local
  sentence-transformers model — no embedding API key required.
- Chunks are stored in a per-session **Chroma** collection.
- Both claim extraction *and* fact-checking re-query this vector store rather than
  trusting the LLM's memory, so every reported fact is traceable to a URL.

## Project structure

```
research-assistant/
├── main.py                  # CLI entry point
├── config.py                 # provider auto-detection, tunable settings
├── models.py                  # shared pydantic state passed between agents
├── utils.py                    # robust JSON parsing for LLM outputs
├── agents/
│   ├── base.py                  # shared BaseAgent class
│   ├── researcher.py             # query planning, scraping, RAG indexing, claim extraction
│   ├── fact_checker.py            # per-claim evidence retrieval + verdict assignment
│   ├── writer.py                   # report synthesis + markdown rendering
│   └── orchestrator.py              # wires the three agents into a pipeline
├── rag/
│   ├── vector_store.py              # Chroma wrapper
│   └── document_loader.py            # chunking + metadata tagging
├── tools/
│   └── web_search.py                  # DuckDuckGo search + page text extraction
├── tests/
│   └── test_agents.py                  # pipeline logic tests using fake LLM/embeddings
└── examples/
    └── sample_report.md                 # static example of the generated output
```

## Setup

**1. Install Ollama and pull a model** (one-time, free, local — this is the LLM):

```bash
# Download Ollama from https://ollama.com/download, then:
ollama pull llama3.2
```

Ollama runs as a background service on `http://localhost:11434` (it starts
automatically after install; if not, run `ollama serve`).

**2. Set up the project:**

```bash
git clone <your-repo-url>
cd research-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # defaults already work, no editing required
```

That's it — no API key, no `.env` editing, no cloud account. If you'd rather use a
hosted model (e.g. for higher-quality output), set `ANTHROPIC_API_KEY` or
`OPENAI_API_KEY` in `.env` and it'll be used automatically instead of Ollama.

## Usage

```bash
python main.py "Impact of GLP-1 drugs on the food industry"
```

This prints the final report to the terminal and saves it to `reports/<slug>-<timestamp>.md`.

Use it as a library instead of the CLI:

```python
from agents.orchestrator import ResearchOrchestrator

orchestrator = ResearchOrchestrator()
state = orchestrator.run("Impact of GLP-1 drugs on the food industry")

print(state.report_markdown)
for claim in state.verified_claims:
    print(claim.verdict, claim.confidence, claim.text)
```

See [`examples/sample_report.md`](examples/sample_report.md) for what the output looks like.

## Testing

The test suite uses LangChain's `FakeListChatModel` and `FakeEmbeddings`, so the
pipeline's logic — state passing, JSON parsing/recovery, claim verification, report
assembly — is fully verified **without any API key or network access**:

```bash
pytest tests/ -v
```

## Configuration

All tunables live in `.env` / `config.py` — sub-query count, sources per query, chunk
size, retrieval depth (`TOP_K_RETRIEVAL`), which Ollama model to use (`OLLAMA_MODEL`),
and an optional hosted-provider override. Provider selection logic: if
`ANTHROPIC_API_KEY` is set, use Anthropic; else if `OPENAI_API_KEY` is set, use OpenAI;
else use local Ollama (the default — nothing needs to be set).

**Choosing an Ollama model:** `llama3.2` (the default) is a good balance of speed and
quality on CPU. For better structured-output reliability (this pipeline asks the LLM
for JSON a lot), try a larger instruct model if your hardware can handle it, e.g.
`ollama pull qwen2.5:7b-instruct` and set `OLLAMA_MODEL=qwen2.5:7b-instruct`.

## Possible extensions

- Swap the sequential orchestrator for a **LangGraph** graph to support branching,
  retries, or parallel sub-agent execution.
- Replace the DuckDuckGo tool with a paid search API (Tavily, SerpAPI, Bing) for higher
  result quality at scale.
- Add a **Critic** agent that reviews the Writer's draft for coherence before saving.
- Persist the vector store across sessions to build a long-lived, cumulative knowledge
  base instead of clearing it per run.
- Wrap `ResearchOrchestrator` in a small FastAPI/Streamlit app for a UI.

## License

MIT — see [LICENSE](LICENSE).
