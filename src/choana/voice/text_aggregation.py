"""Text aggregation for TTS: release the first clause of each reply early.

Pipecat's default aggregator sends text to TTS one sentence at a time. With
streaming TTS (~130 ms to first audio), the remaining delay is waiting for the
LLM to finish the first sentence: 300-900 ms in the 2026-11-19 measurements.

FirstClauseAggregator behaves exactly like Pipecat's SimpleTextAggregator, except
that until the first piece of a reply has been released, it also releases text at
a clause boundary (",", ";", ":", dash) once at least ``min_chars`` have
accumulated. Only the first piece is cut early, so the rest of the reply keeps
whole-sentence prosody.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator, _LookaheadState

CLAUSE_END = ",;:—–"


class FirstClauseAggregator(SimpleTextAggregator):
    def __init__(self, min_chars: int = 24, **kwargs):
        super().__init__(**kwargs)
        self._min_chars = min_chars
        self._first_released = False

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        if self._aggregation_type == TextType.TOKEN:
            async for agg in super().aggregate(text):
                yield agg
            return
        for char in text:
            self._text += char
            result = await self._check_sentence_with_lookahead(char)
            if result:
                self._first_released = True
                yield result
                continue
            if self._first_released or not char.isspace():
                continue
            head = self._text.rstrip()
            if (
                len(head) >= self._min_chars
                and head[-1] in CLAUSE_END
                and self._lookahead_state == _LookaheadState.IDLE
            ):
                self._first_released = True
                self._text = ""
                yield Aggregation(text=head.strip(), type=TextType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        result = await super().flush()
        self._first_released = False  # flush marks the end of an LLM response
        return result

    async def reset(self):
        await super().reset()
        self._first_released = False

    async def handle_interruption(self):
        await super().handle_interruption()
        self._first_released = False
