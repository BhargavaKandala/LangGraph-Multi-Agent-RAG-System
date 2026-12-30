"""Call the local Ollama model, falling back from GPU to CPU if the GPU run fails."""
import logging

import httpx
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)
MODEL = "llama3"


def _chat(num_gpu=None):
    # num_gpu=None lets Ollama choose; 0 forces CPU-only inference.
    extra = {} if num_gpu is None else {"num_gpu": num_gpu}
    return ChatOllama(model=MODEL, temperature=0.7, **extra)


def invoke_with_fallback(messages, chat=_chat):
    """Try Ollama's default device, then retry once on the CPU."""
    try:
        return chat().invoke(messages)
    except (ConnectionError, httpx.ConnectError):
        raise  # Ollama is not running, so a CPU retry cannot help.
    except Exception as e:
        logger.warning("Default run failed (%s). Retrying on the CPU.", e)
        return chat(num_gpu=0).invoke(messages)
