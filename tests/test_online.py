"""Tests for the online decision layer, on synthetic tracks and judge answers."""

import itertools

import numpy as np
import pytest

from rvos.online import (
    CONFIRMED,
    CachedJudge,
    DecisionConfig,
    EvidenceLedger,
    JudgeCall,
    Votes,
    output_mask,
    parse_overrides,
    run_decider,
    select_context_frames,
    variant,
    vote,
)

HEIGHT, WIDTH = 40, 60


def box(x, y, w=10, h=10):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y : y + h, x : x + w] = True
    return mask


TRACKS = {0: box(2, 2), 1: box(30, 2), 2: box(2, 25)}


def judge(answer_at, every=2, num_frames=80):
    """A cached judge answering every `every` frames with the mask of `answer_at(t)`.

    `answer_at` returns a track id, a list of them, or None for "names nothing".
    """
    calls = []
    for t in range(0, num_frames, every):
        answer = answer_at(t)
        if answer is None:
            mask = None
        else:
            ids = answer if isinstance(answer, list) else [answer]
            mask = np.logical_or.reduce([TRACKS[i] for i in ids])
        calls.append(JudgeCall(t, tuple(select_context_frames(t)), mask))
    return CachedJudge(calls)


def run(answer_at, config=None, tracks_at=None, num_frames=80, **kwargs):
    tracks_at = tracks_at or (lambda t: dict(TRACKS))
    decisions, injected = run_decider(
        num_frames, tracks_at, judge(answer_at, num_frames=num_frames), config, **kwargs
    )
    return decisions, injected


def events(decisions, word):
    return [d.frame_index for d in decisions if any(word in e for e in d.events)]


# -- context frames and votes


def test_context_frames_cover_the_start_and_the_newest_frame():
    assert select_context_frames(0) == [0]
    assert select_context_frames(3) == [0, 1, 2, 3]
    frames = select_context_frames(100)
    assert frames[0] == 0 and frames[-1] == 100 and len(frames) == 5
    assert all(a < b for a, b in itertools.pairwise(frames))
    gaps = np.diff(frames)
    assert gaps[0] > gaps[-1]  # sparse far back, dense near the present


@pytest.mark.parametrize("t", range(40))
def test_context_frames_never_look_ahead(t):
    frames = select_context_frames(t, count=5)
    assert max(frames) == t and len(set(frames)) == len(frames)


def test_vote_uses_coverage_so_a_plural_mask_votes_for_every_object():
    votes = vote(TRACKS[0] | TRACKS[1], TRACKS)
    assert votes.for_track == {0: True, 1: True, 2: False}
    assert votes.explained == pytest.approx(1.0)
    assert not votes.none


def test_vote_for_nothing_and_for_an_untracked_region():
    assert vote(None, TRACKS).none
    elsewhere = vote(box(45, 25), TRACKS)
    assert not any(elsewhere.for_track.values()) and elsewhere.explained == 0.0


def test_evidence_builds_up_and_fades():
    ledger = EvidenceLedger(rate=0.5)
    yes = Votes({0: True, 1: False}, False, 1.0, {})
    for _ in range(3):
        ledger.add(yes)
    assert ledger.score(0) == pytest.approx(0.875) and ledger.score(1) == 0.0
    ledger.add(Votes({0: False}, False, 1.0, {}))
    assert ledger.score(0) == pytest.approx(0.4375)
    ledger.add(Votes({0: True}, False, 1.0, {}), weight=0.0)  # nothing new seen
    assert ledger.score(0) == pytest.approx(0.4375)


# -- the state machine


def test_a_consistent_answer_is_confirmed_and_output():
    decisions, _ = run(lambda t: 1)
    assert decisions[0].selected == (1,)  # the leader is output before confirmation
    confirmed = [d.frame_index for d in decisions if d.status == CONFIRMED]
    assert confirmed and confirmed[0] > 0
    assert decisions[-1].selected == (1,) and decisions[-1].status == CONFIRMED
    assert output_mask(decisions[-1], TRACKS, (HEIGHT, WIDTH)).sum() == TRACKS[1].sum()


def test_a_single_wrong_answer_does_not_switch_a_confirmed_target():
    decisions, _ = run(lambda t: 0 if t == 40 else 1)
    assert not events(decisions, "switch")
    assert all(d.selected == (1,) for d in decisions[20:])


def test_lasting_new_evidence_switches_the_target():
    decisions, _ = run(lambda t: 0 if t < 30 else 1, num_frames=120)
    switches = events(decisions, "switch")
    assert len(switches) == 1 and switches[0] > 30
    assert decisions[-1].selected == (1,)
    # It never outputs both objects for a single-object sentence.
    assert all(len(d.selected) <= 1 for d in decisions)


def test_overwriting_follows_every_answer():
    decisions, _ = run(lambda t: 0 if t == 40 else 1, variant("overwrite"))
    assert decisions[40].selected == (0,)
    assert decisions[48].selected == (1,)


def test_a_plural_sentence_selects_several_tracks():
    decisions, _ = run(lambda t: [0, 1])
    assert decisions[-1].selected == (0, 1)


def test_naming_nothing_selects_nothing():
    decisions, _ = run(lambda t: None)
    assert decisions[-1].selected == ()
    assert not output_mask(decisions[-1], TRACKS, (HEIGHT, WIDTH)).any()


def test_a_hidden_target_is_kept_not_replaced():
    def tracks_at(t):
        tracks = dict(TRACKS)
        if 30 <= t < 40:
            del tracks[1]  # the target is occluded for ten frames
        return tracks

    decisions, _ = run(lambda t: 1 if not 30 <= t < 40 else 0, tracks_at=tracks_at)
    hidden = [d for d in decisions if d.hidden]
    assert hidden and all(d.selected == (1,) for d in hidden)
    assert not events(decisions, "switch")
    assert events(decisions, "target hidden") and events(decisions, "target back")
    assert decisions[-1].selected == (1,)


def test_an_untracked_target_falls_back_to_the_judge_mask():
    target = box(45, 25)

    def answer(t):
        return None

    calls = [JudgeCall(t, tuple(select_context_frames(t)), target) for t in range(0, 40, 2)]
    decisions, _ = run_decider(40, lambda t: dict(TRACKS), CachedJudge(calls))
    later = decisions[-1]
    assert later.override_mask is not None
    assert np.array_equal(output_mask(later, TRACKS, (HEIGHT, WIDTH)), target)

    decisions, _ = run_decider(
        40, lambda t: dict(TRACKS), CachedJudge(calls), variant("no_fallback")
    )
    assert decisions[-1].override_mask is None


def test_a_single_candidate_is_confirmed_at_once():
    only = {1: TRACKS[1]}
    decisions, _ = run(lambda t: 1, tracks_at=lambda t: dict(only))
    assert decisions[0].status == CONFIRMED


def test_an_injected_fault_is_corrected():
    decisions, injected = run(lambda t: 1, num_frames=120, inject_at=40)
    assert injected is not None and decisions[injected].selected != (1,)
    recovered = [d.frame_index for d in decisions[injected:] if d.selected == (1,)]
    assert recovered, "the system never returned to the right track"
    assert recovered[0] - injected <= 24


def test_event_triggers_ask_the_judge_sooner():
    def tracks_at(t):
        tracks = {0: TRACKS[0], 1: TRACKS[1]}
        if t >= 13:
            tracks[2] = TRACKS[2]  # a new object appears at frame 13
        return tracks

    with_triggers, _ = run(lambda t: 1, tracks_at=tracks_at)
    without, _ = run(lambda t: 1, DecisionConfig(event_triggers=False), tracks_at=tracks_at)
    judged = [d.frame_index for d in with_triggers if d.judge_frame is not None]
    assert any(13 <= t < 16 for t in judged)
    assert not any(13 <= d.frame_index < 16 and d.judge_frame is not None for d in without)


def test_the_judge_is_never_read_about_a_later_frame():
    decisions, _ = run(lambda t: 1)
    for d in decisions:
        if d.judge_frame is not None:
            assert d.judge_frame <= d.frame_index


def test_a_cached_judge_rejects_answers_that_saw_the_future():
    with pytest.raises(ValueError):
        CachedJudge([JudgeCall(4, (0, 5), None)])


def test_overrides_are_typed():
    assert parse_overrides(["judge_interval=6", "event_triggers=false", "evidence_rate=0.5"]) == {
        "judge_interval": 6,
        "event_triggers": False,
        "evidence_rate": 0.5,
    }
    with pytest.raises(ValueError):
        parse_overrides(["no_such_field=1"])


def test_overwriting_forgets_tracks_the_latest_answer_did_not_see():
    def tracks_at(t):
        tracks = dict(TRACKS)
        if t >= 20:
            del tracks[0]  # track 0, named early on, leaves the scene
        return tracks

    decisions, _ = run(lambda t: 0 if t < 20 else 1, variant("overwrite"), tracks_at=tracks_at)
    assert decisions[-1].selected == (1,)
    assert decisions[-1].scores.get(0, 0.0) == 0.0
