"""Factories for the Pipecat eval harness, so evals run fully offline.

Referenced from scenario YAML as ``factory: choana.evals.factories.<name>``.
"""

from __future__ import annotations

import os


def local_judge(cfg: dict):
    """Judge LLM: the local vLLM server (OpenAI-compatible).

    Caveat: in Milestone 0 the judge is the same model as the bot, so it may be
    lenient toward its own style. Move the judge to the L2 model on another
    Spark before reporting judged results.
    """
    from pipecat.services.openai.llm import OpenAILLMService

    return OpenAILLMService(
        base_url=os.environ.get("CHOANA_JUDGE_URL", "http://localhost:8000/v1"),
        api_key="not-needed",
        settings=OpenAILLMService.Settings(
            model=cfg.get("model", "lightning"),
            temperature=0.0,
            extra={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        ),
    )
