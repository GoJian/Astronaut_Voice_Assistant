from speech_server.chunking import chunk_for_tts, normalize_for_speech, split_sentences


def test_normalize_strips_markdown():
    text = "## Status\n- **Cabin** pressure is `nominal`.\n1. Check the [valve](http://x)."
    assert normalize_for_speech(text) == "Status Cabin pressure is nominal. Check the valve."


def test_code_blocks_are_not_spoken():
    assert normalize_for_speech("Run this:\n```\nrm -rf /\n```\nDone.") == "Run this: Done."


def test_split_sentences_keeps_decimal_numbers():
    assert split_sentences("Pressure is 14.7 psi. Next step.") == ["Pressure is 14.7 psi.", "Next step."]


def test_numbers_are_spelled_out():
    # Regression: M0 eval run 2, Magpie read "239,000" as "ten sine".
    assert normalize_for_speech("about 239,000 miles") == "about two hundred and thirty-nine thousand miles"
    assert normalize_for_speech("14.7 psi") == "fourteen point seven psi"
    assert normalize_for_speech("Apollo 11 landed in 1969.") == "Apollo eleven landed in nineteen sixty-nine."
    assert normalize_for_speech("at 85% charge") == "at eighty-five percent charge"


def test_short_text_is_one_chunk():
    assert chunk_for_tts("Copy that.") == ["Copy that."]


def test_first_chunk_is_cut_at_a_clause():
    text = "Cabin pressure is nominal, and the next step is to verify the valve position before proceeding."
    chunks = chunk_for_tts(text, first_max=48)
    assert chunks[0] == "Cabin pressure is nominal,"
    assert " ".join(chunks) == text


def test_conjunction_moves_to_second_chunk():
    chunks = chunk_for_tts("The scrubber removes carbon dioxide from the air and keeps the crew alert.", first_max=48)
    assert chunks[0] == "The scrubber removes carbon dioxide from the air"
    assert chunks[1].startswith("and keeps")


def test_later_sentences_stay_whole():
    text = "Okay. The Moon is about three hundred eighty four thousand kilometers away on average."
    assert chunk_for_tts(text, first_max=20) == [
        "Okay.",
        "The Moon is about three hundred eighty four thousand kilometers away on average.",
    ]


def test_no_chunk_is_lost_or_empty():
    text = "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen."
    chunks = chunk_for_tts(text, first_max=20, max_chars=40)
    assert all(chunks) and all(len(c) <= 40 for c in chunks)
    assert " ".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_empty_input():
    assert chunk_for_tts("   ") == []


def test_never_splits_inside_a_spoken_number():
    # Regression: M0 eval split "two hundred | and forty thousand", breaking prosody.
    text = "The moon is about two hundred and forty thousand miles away from Earth."
    chunks = chunk_for_tts(text, first_max=32)
    assert not any(c.endswith("hundred") for c in chunks)
    assert any("two hundred and forty thousand" in c for c in chunks)


def test_spelled_out_numbers_stay_in_one_chunk():
    chunks = chunk_for_tts("It is roughly 384,400 kilometers, give or take a few thousand.", first_max=24)
    assert any("three hundred and eighty-four thousand four hundred" in c for c in chunks)
