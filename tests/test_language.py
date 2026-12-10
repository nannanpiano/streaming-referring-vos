"""Tests for reading the vision-language model's answers.

Importing `rvos.language` needs `transformers`, but none of these tests load a model.
"""

from rvos.language import parse_phrase, parse_track_ids, select_tracks


def test_parse_phrase_strips_quotes_and_punctuation():
    assert parse_phrase('"Elephant".') == "elephant"
    assert parse_phrase("  red car\n") == "red car"


def test_parse_phrase_keeps_the_first_line_and_three_words():
    assert parse_phrase("large grey african elephant\nbecause it faces us") == "large grey african"


def test_parse_phrase_of_empty_answer():
    assert parse_phrase("") == ""


def test_parse_track_ids_reads_a_json_list():
    assert parse_track_ids("[1, 3]", [0, 1, 2, 3]) == [1, 3]
    assert parse_track_ids("The answer is [2].", [0, 1, 2]) == [2]
    assert parse_track_ids("[]", [0, 1]) == []


def test_parse_track_ids_drops_ids_that_are_not_candidates():
    assert parse_track_ids("[1, 7]", [0, 1]) == [1]


def test_parse_track_ids_drops_duplicates_and_non_integers():
    assert parse_track_ids('[1, 1, "2", 0.5, true]', [0, 1, 2]) == [1]


def test_parse_track_ids_of_unreadable_answer():
    assert parse_track_ids("object two", [0, 1, 2]) == []
    assert parse_track_ids("[1, 2", [0, 1, 2]) == []


class _FakeModel:
    """Stands in for a vision-language model and remembers the prompt it was given."""

    def __init__(self, answer):
        self.answer = answer
        self.prompt = None

    def ask(self, images, prompt, max_new_tokens=64):
        self.prompt = prompt
        return self.answer


def test_select_tracks_puts_the_facts_in_the_prompt_only_when_given():
    vlm = _FakeModel("[1]")
    chosen, answer = select_tracks(vlm, [], "the fastest dog", [0, 1], facts="Object 1: moved 40%")
    assert chosen == [1] and answer == "[1]"
    assert "Object 1: moved 40%" in vlm.prompt and "the fastest dog" in vlm.prompt

    select_tracks(vlm, [], "the fastest dog", [0, 1])
    assert "measurements" not in vlm.prompt
