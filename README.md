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

## Setup Instructions

### 1. Pull the Local Model
Ensure the Ollama application is running, then open your terminal and pull the 8B Llama 3 model:
```bash
ollama pull llama3

2. Configure the Virtual Environment
Clone this repository and set up an isolated virtual environment using uv:

Bash
uv venv venv

# Activate the environment (Windows PowerShell)
.\venv\Scripts\activate

# Activate the environment (macOS/Linux)
source venv/bin/activate
3. Install Dependencies
Install the required LangChain and LangGraph packages:

Bash
uv pip install -r requirements.txt
Usage
Once your environment is activated and Ollama is running in the background, execute the main orchestration script:

Bash
python main.py
Note on Hardware
The system communicates with Ollama locally via http://127.0.0.1:11434. If you encounter NVIDIA CUDA driver errors on your local machine, you can force the ChatOllama instance in agents.py to run on the CPU by setting num_gpu=0.

Author: Bhargava Kandala