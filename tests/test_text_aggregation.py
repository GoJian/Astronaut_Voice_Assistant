import asyncio

import pytest

pytest.importorskip("pipecat")

from choana.voice.text_aggregation import FirstClauseAggregator  # noqa: E402


async def _run(agg, tokens):
    out = []
    for t in tokens:
        async for a in agg.aggregate(t):
            out.append(a.text)
    last = await agg.flush()
    if last and last.text:
        out.append(last.text)
    return out


def tokens(text, size=3):
    return [text[i : i + size] for i in range(0, len(text), size)]


def test_first_clause_released_early_then_sentences():
    text = "It helps to run through the checklist, step by step, slowly. Breathing matters too. Ask for help."
    out = asyncio.run(_run(FirstClauseAggregator(min_chars=24), tokens(text)))
    assert out[0] == "It helps to run through the checklist,"
    assert out[1] == "step by step, slowly."  # later commas do not split
    assert out[2:] == ["Breathing matters too.", "Ask for help."]


def test_short_clause_waits_for_more_text():
    out = asyncio.run(_run(FirstClauseAggregator(min_chars=24), tokens("Okay, sure. The Moon is far.")))
    assert out == ["Okay, sure.", "The Moon is far."]


def test_each_response_gets_its_own_early_clause():
    agg = FirstClauseAggregator(min_chars=10)

    async def two():
        a = await _run(agg, tokens("First reply goes here, then more."))
        b = await _run(agg, tokens("Second reply starts, and continues."))
        return a, b

    a, b = asyncio.run(two())
    assert a[0] == "First reply goes here,"
    assert b[0] == "Second reply starts,"


def test_digit_groups_are_not_clause_boundaries():
    out = asyncio.run(_run(FirstClauseAggregator(min_chars=10), tokens("The Moon is about 384,400 kilometers away.")))
    assert out == ["The Moon is about 384,400 kilometers away."]
