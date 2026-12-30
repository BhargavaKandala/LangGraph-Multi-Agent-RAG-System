# LangGraph Multi-Agent RAG System

An autonomous multi-agent workflow built with [LangGraph](https://python.langchain.com/docs/langgraph) and local LLMs. This system coordinates a "Researcher" agent that retrieves real-time data from the web and a "Writer" agent that synthesizes the findings into a cohesive, formatted output.

## Architecture

This project moves beyond standard linear prompts by utilizing an agentic state machine:
* **Researcher Node:** Utilizes DuckDuckGo Search (`ddgs`) with built-in retry logic to fetch real-time intelligence.
* **Writer Node:** Leverages Llama 3 to draft content strictly based on the retrieved context (Retrieval-Augmented Generation principles).
* **State Management:** Utilizes a typed shared memory state (`AgentState`) to pass the data baton between agents seamlessly.

## Prerequisites

Before running this project, you must have the following installed:
1. **Python 3.9+**
2. **Ollama:** You must have the [Ollama](https://ollama.com/) application installed and actively running in the background to host the local Llama 3 model.
3. **uv (Recommended):** An ultra-fast Python package installer.

## Setup

```bash
ollama pull llama3

uv venv venv
.\venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate        # macOS / Linux

uv pip install -r requirements.txt
python main.py
```

Change the topic in `main.py`.

## Behaviour worth knowing

- **GPU to CPU fallback:** `llm.py` tries Ollama's default device first. If that run fails, for example with a CUDA error, it retries once on the CPU.
- **No sources, no article:** if every search attempt fails, the writer says so instead of using the model's own knowledge.
- **What "RAG" means here:** the context comes from live web search. There is no document store or embedding index.

## Tests

```bash
python -m unittest
```

They need no model and no network.

Author: Bhargava Kandala
