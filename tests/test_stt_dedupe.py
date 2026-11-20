import pytest

pytest.importorskip("pipecat")

from choana.voice.nemotron_stt import dedupe_boundary  # noqa: E402


def test_drops_word_split_across_segments():
    # Regression: 2026-11-19 eval runs 12-13, "spacewalk, I | I was wondering".
    assert dedupe_boundary("So before the next spacewalk, I", "I was wondering") == "was wondering"


def test_ignores_case_and_punctuation():
    assert dedupe_boundary("Check the valve.", "Valve position is closed") == "position is closed"


def test_keeps_unrelated_segments():
    assert dedupe_boundary("I was wondering.", "How do astronauts keep calm") == "How do astronauts keep calm"


def test_keeps_single_word_segment():
    assert dedupe_boundary("Say it again", "again") == "again"


def test_empty_previous():
    assert dedupe_boundary("", "hello there") == "hello there"
