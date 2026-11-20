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

import re
from collections.abc import AsyncIterator, Callable

from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator, _LookaheadState

CLAUSE_END = ",;:—–"

# ---- output guard ------------------------------------------------------------------------
# While the health profile is active, the model must not state a health value itself: values
# reach the listener only as verified readouts from the mission core, which never pass
# through this aggregator (they are TTSSpeakFrames). A sentence the model writes that looks
# like a health value is replaced before it reaches TTS.

_NUM_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundred)"
)
_NUM = rf"(?:\d+(?:[.,]\d+)?|{_NUM_WORD}(?:[\s-]+(?:and\s+)?{_NUM_WORD})*(?:\s+point\s+{_NUM_WORD})?)"
# Units that only mean a health value. "percent" and plain "degrees" are left to the vital-name
# pattern below, so trivia ("the Moon reflects 12 percent of sunlight") is not blocked.
_UNIT = (
    r"(?:bpm|beats?\s+(?:a|per)\s+minute|breaths?\s+(?:a|per)\s+minute|"
    r"degrees?\s+(?:celsius|fahrenheit|c|f)\b|°\s*[cf]\b|mm\s*hg|millimeters?\s+of\s+mercury)"
)
_VITAL = (
    r"(?:heart\s*rate|pulse|blood\s+oxygen|oxygen\s+(?:level|saturation|sat)|spo2|saturation|"
    r"temperature|fever|blood\s+pressure|respiratory\s+rate|breathing\s+rate)"
)
_TIME = r"(?!\s*(?:minutes?|seconds?|hours?|days?|weeks?|times?)\b)"
_HEALTH_VALUE = re.compile(
    rf"\b{_NUM}\s*-?\s*{_UNIT}(?![a-z])|\b{_VITAL}\b[^.?!]{{0,30}}?\b{_NUM}\b{_TIME}"
    rf"|\b{_NUM}\s+out\s+of\s+(?:ten|10)\b",  # a symptom severity
    re.IGNORECASE,
)
GUARD_REPLACEMENT = "I won't state a health value myself. Ask me to check, and I'll read you the verified one."


def health_value_claim(text: str) -> str | None:
    """The part of `text` that states a health value, or None."""
    m = _HEALTH_VALUE.search(text)
    return m.group(0) if m else None


# A claim that something has been done in the record (logged, confirmed, escalated, sent).
# Only the core's readouts ("Logged: ...", "Escalation 2 ... Not yet acknowledged.") may say so:
# the model once narrated a whole intake as "recorded" and "now logged" without calling a tool
# (lab F25). Intentions ("I'll log that") are allowed; claims of a done state are not.
_DONE = r"(?:logged|recorded|saved|stored|confirmed|escalated|sent|notified|filed|submitted|acknowledged)"
_STATUS_CLAIM = re.compile(
    rf"\b(?:is|was|are|were|has\s+been|have\s+been|been|got|now)\s+(?:now\s+|been\s+|already\s+)?{_DONE}\b"
    rf"|\bI(?:'ve|\s+have)\s+(?:now\s+|already\s+)?{_DONE}\b"
    rf"|\b(?:logged|recorded|saved|escalated)\s+(?:it|that|this|your|the)\b",
    re.IGNORECASE,
)
STATUS_REPLACEMENT = "I can't confirm that myself. Only the mission core's readout confirms what is in the record."


def status_claim(text: str) -> str | None:
    """The part of `text` that claims a record action is done, or None."""
    m = _STATUS_CLAIM.search(text)
    return m.group(0) if m else None


class FirstClauseAggregator(SimpleTextAggregator):
    """See the module docstring. With `guard`, each released piece of text is passed through
    it; the guard returns replacement text, or None to keep the piece."""

    def __init__(self, min_chars: int = 24, guard: Callable[[str], str | None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._min_chars = min_chars
        self._first_released = False
        self.guard = guard

    def _guarded(self, agg: Aggregation | None) -> Aggregation | None:
        if agg is None or self.guard is None or agg.type == TextType.TOKEN:
            return agg
        replacement = self.guard(agg.text)
        return agg if replacement is None else Aggregation(text=replacement, type=agg.type)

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
                yield self._guarded(result)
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
                yield self._guarded(Aggregation(text=head.strip(), type=TextType.SENTENCE))

    async def flush(self) -> Aggregation | None:
        result = await super().flush()
        self._first_released = False  # flush marks the end of an LLM response
        return self._guarded(result)

    async def reset(self):
        await super().reset()
        self._first_released = False

    async def handle_interruption(self):
        await super().handle_interruption()
        self._first_released = False
