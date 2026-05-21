# LangSmith Python Demo App

This project is a small Python application that demonstrates LangSmith tracing with a simple QA flow and a local evaluation loop.

## What it demonstrates

- Nested traced functions using `@traceable`
- A single-question workflow (`ask` command)
- A batch evaluation workflow (`eval` command)
- Real model calls using OpenAI or Anthropic (optional)
- Environment-variable-based LangSmith configuration

## Prerequisites

- Python 3.10+
- A LangSmith account and API key (for viewing traces)

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -e .
```

If you want real model calls (OpenAI/Anthropic), install optional model deps:

```bash
pip install -e '.[models]'
```

3. Configure environment variables:

```bash
cp .env.example .env
# Edit .env and set at least LANGSMITH_API_KEY.
# For provider=openai, also set OPENAI_API_KEY.
# For provider=anthropic, also set ANTHROPIC_API_KEY.
```

## Run

Ask one question:

```bash
python -m langsmith_demo.app ask "What is LangSmith used for?"
```

Ask one question with OpenAI (real latency + token usage in traces):

```bash
python -m langsmith_demo.app ask "What is LangSmith used for?" --provider openai
```

Ask one question with Anthropic:

```bash
python -m langsmith_demo.app ask "What is LangSmith used for?" --provider anthropic
```

Run local evaluation:

```bash
python -m langsmith_demo.app eval
```

Run evaluation with a model provider:

```bash
python -m langsmith_demo.app eval --provider openai
```

## View traces

When `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is set, open your LangSmith project (`LANGSMITH_PROJECT`) in the LangSmith UI to inspect traces.

When using `--provider openai` or `--provider anthropic`, model request latency and token usage are captured in LangSmith traces through LangSmith SDK wrappers.
