"""Text preparation for sentence-level TTS.

Magpie synthesizes a whole chunk before returning audio, and its run time grows
with the length of the audio (about 0.3x real time on a DGX Spark). Time to
first audio is therefore set by the first chunk, so the first chunk is cut
short at a natural clause boundary, and later chunks can be longer.

Pure Python with no dependencies, so it is unit-tested on any machine.
"""

from __future__ import annotations

import re

_MARKDOWN = [
    (re.compile(r"```.*?```", re.S), " "),  # code blocks are never spoken
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M), ""),
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),
]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
# Preferred split points inside a sentence, strongest first.
_CLAUSE_MARKS = [
    re.compile(r"[;:—–]\s+"),
    re.compile(r",\s+"),
    re.compile(r"\s+(?:and|but|so|because|which|then|or)\s+"),
]


_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)(?![\w])")


def _spoken_number(m: re.Match) -> str:
    """Digits -> words. Magpie mispronounces digit strings ("239,000" -> "ten sine")."""
    from num2words import num2words  # pure Python; imported lazily to keep tests light

    whole, frac, pct = m.group(1).replace(",", ""), m.group(2), m.group(3)
    value = int(whole)
    if not frac and not pct and len(whole) == 4 and 1100 <= value <= 2099:
        words = num2words(value, to="year")
    elif frac:
        words = num2words(value) + " point " + " ".join(num2words(int(d)) for d in frac[1:])
    else:
        words = num2words(value)
    # num2words adds commas ("two hundred and thirty-nine thousand, ..."); they would
    # become pauses and clause split points, so drop them.
    return words.replace(",", "") + (" percent" if pct else "")


def normalize_for_speech(text: str) -> str:
    """Remove markup a voice should not read aloud, spell out numbers, collapse whitespace."""
    for pattern, repl in _MARKDOWN:
        text = pattern.sub(repl, text)
    text = _NUMBER.sub(_spoken_number, text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


_NUMBER_WORD = re.compile(
    r"^(?:\d[\d,.]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"million|billion|point)$",
    re.I,
)
# Words after which a number usually continues: "two hundred | and forty", "384, | 400".
_MAGNITUDE = re.compile(r"^(?:\d[\d,.]*|hundred|thousand|million|billion|point)$", re.I)


def _words_around(sentence: str, start: int, end: int) -> tuple[str, str]:
    before = sentence[:start].rstrip(" ,").rsplit(" ", 1)[-1].strip(",.;:")
    after = sentence[end:].lstrip().split(" ", 1)[0].strip(",.;:")
    return before, after


def _inside_number(sentence: str, start: int, end: int, strict: bool = False) -> bool:
    """True if a split at [start, end) would cut a spoken number.

    Clause marks (strict=False) only block after a magnitude word or digits, so
    "two hundred, and forty" is kept whole while a list like "one, two" can split.
    Plain spaces (strict=True) never split between two number words.
    """
    before, after = _words_around(sentence, start, end)
    if after.lower() == "and" and _MAGNITUDE.match(before):
        return True  # "two hundred | and forty"
    head = _NUMBER_WORD if strict else _MAGNITUDE
    return bool(head.match(before)) and bool(_NUMBER_WORD.match(after))


def _split_clause(sentence: str, max_chars: int, min_chars: int) -> tuple[str, str]:
    """Split ``sentence`` at the best clause boundary at or before ``max_chars``.

    Returns (head, rest). If no acceptable boundary exists, falls back to the
    last space before ``max_chars``; returns (sentence, "") if it already fits.
    """
    if len(sentence) <= max_chars:
        return sentence, ""
    window = sentence[: max_chars + 1]
    for mark in _CLAUSE_MARKS:
        cuts = [
            m for m in mark.finditer(window)
            if m.start() >= min_chars and not _inside_number(sentence, m.start(), m.end())
        ]
        if cuts:
            cut = cuts[-1]
            head = sentence[: cut.start()] + sentence[cut.start() : cut.end()].strip(" ")
            # Keep conjunctions with the second half: "... checked, and" reads badly.
            if mark is _CLAUSE_MARKS[2]:
                head = sentence[: cut.start()]
                return head.strip(), sentence[cut.start() :].strip()
            return head.strip(), sentence[cut.end() :].strip()
    space = window.rfind(" ")
    while space >= min_chars and _inside_number(sentence, space, space + 1, strict=True):
        space = window.rfind(" ", 0, space)
    if space < min_chars:
        return sentence, ""
    return sentence[:space].strip(), sentence[space:].strip()


def chunk_for_tts(text: str, first_max: int = 48, max_chars: int = 180, min_chars: int = 12) -> list[str]:
    """Split text into TTS chunks: a short first chunk, then whole sentences.

    Long sentences after the first chunk are split at clause boundaries so that
    no chunk exceeds ``max_chars``. Very short sentences are not merged: each
    one is quick to synthesize and keeps natural sentence-final prosody.
    """
    text = normalize_for_speech(text)
    if not text:
        return []
    chunks: list[str] = []
    for sentence in split_sentences(text):
        limit = first_max if not chunks else max_chars
        rest = sentence
        while rest:
            head, rest = _split_clause(rest, limit, min_chars)
            chunks.append(head)
            limit = max_chars
    return chunks
