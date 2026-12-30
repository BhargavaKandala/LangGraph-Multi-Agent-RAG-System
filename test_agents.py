"""Run with: python -m unittest. No model or network needed."""
import unittest
from unittest.mock import patch

import httpx

import agents
import llm
import tools


class Fake:
    def __init__(self, error=None):
        self.error = error

    def invoke(self, _):
        if self.error:
            raise self.error
        return "ok"


class FallbackTest(unittest.TestCase):
    def run_with(self, first_error):
        calls = []

        def chat(num_gpu=None):
            calls.append(num_gpu)
            return Fake(first_error if num_gpu is None else None)

        return calls, lambda: llm.invoke_with_fallback([], chat=chat)

    def test_retries_on_cpu(self):
        calls, run = self.run_with(RuntimeError("CUDA error"))
        self.assertEqual(run(), "ok")
        self.assertEqual(calls, [None, 0])

    def test_no_retry_when_default_works(self):
        calls, run = self.run_with(None)
        self.assertEqual(run(), "ok")
        self.assertEqual(calls, [None])

    def test_no_retry_when_ollama_is_down(self):
        for error in (ConnectionError("down"), httpx.ConnectError("down")):
            calls, run = self.run_with(error)
            with self.assertRaises(type(error)):
                run()
            self.assertEqual(calls, [None])


class NoSourcesTest(unittest.TestCase):
    def test_failed_search_returns_nothing(self):
        with patch.object(tools, "DuckDuckGoSearchRun") as search:
            search.return_value.run.side_effect = RuntimeError("offline")
            self.assertEqual(tools.perform_search("x"), "")

    def test_writer_does_not_call_the_model(self):
        with patch.object(agents, "invoke_with_fallback") as model:
            out = agents.writer_node({"topic": "x", "research_data": [""], "blog_post": ""})
        model.assert_not_called()
        self.assertIn("No sources", out["blog_post"])


if __name__ == "__main__":
    unittest.main()
