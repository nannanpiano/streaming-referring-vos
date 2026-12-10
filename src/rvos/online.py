"""The online decision layer: which tracks a sentence refers to, frame by frame.

Two sources feed it, both strictly causal:

- tracks: every instance of the referred kind of object, followed with a
  persistent id (SAM 3, see `rvos.streaming`);
- a judge: a referring segmentation model that, given a few frames up to time
  t and the sentence, returns a mask on frame t (Sa2VA, see `rvos.sa2va_judge`).

The judge says *what* the sentence means; the tracks say *which object is which*
over time. This module turns the judge's masks into votes for tracks, keeps the
votes as evidence, and runs a small state machine that decides when a target is
confirmed and when the evidence says it was wrong and must be switched:

    undecided -> tentative -> confirmed -> (switch) -> tentative -> ...

Until it is confirmed, the current leader is output. A confirmed target is only
replaced when another one leads on several judgements that saw new frames, so a
single wrong answer does not flip the output. A target that is hidden is kept,
not replaced; if it stays hidden long enough it is treated as lost.

Nothing here touches a model, so the same code runs on cached results of the
tracker and the judge (see `rvos.caches`), on a CPU.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

UNDECIDED, TENTATIVE, CONFIRMED = "undecided", "tentative", "confirmed"


# --------------------------------------------------------------------------- judge


@dataclass(frozen=True)
class JudgeCall:
    """One answer of the judge."""

    # The frame the answer is about: the newest frame the judge saw.
    frame_index: int
    # Every frame the judge saw, in time order.
    context: tuple[int, ...]
    # (H, W) mask on `frame_index` of what the sentence refers to; None if the
    # judge named nothing.
    mask: np.ndarray | None


class JudgeSource(Protocol):
    def latest(self, t: int) -> JudgeCall | None:
        """The judge's most recent answer about a frame no later than t."""


class CachedJudge:
    """A judge whose answers were computed beforehand, each from frames up to its own time."""

    def __init__(self, calls: Sequence[JudgeCall]):
        self.calls = sorted(calls, key=lambda call: call.frame_index)
        self._frames = [call.frame_index for call in self.calls]
        for call in self.calls:
            if max(call.context) > call.frame_index:
                raise ValueError(f"judge call at frame {call.frame_index} saw a later frame")

    def latest(self, t: int) -> JudgeCall | None:
        position = bisect_right(self._frames, t)
        return self.calls[position - 1] if position else None


def select_context_frames(t: int, count: int = 5) -> list[int]:
    """Frames, from 0 to t, to show the judge at time t: dense near t, sparse far back.

    Positions u in [0, 1] are mapped by phi(u) = 1 - (1 - u)^2, the dense-to-sparse
    retention of ORVOS, so the judge always sees the start of the stream and the
    newest frame, and more of the recent past than of the distant one.
    """
    if t < 0:
        raise ValueError("t must be non-negative")
    if count < 1:
        raise ValueError("count must be at least 1")
    if t + 1 <= count:
        return list(range(t + 1))
    frames = []
    for u in np.linspace(0.0, 1.0, count):
        frame = round(t * (1.0 - (1.0 - u) ** 2))
        if frames and frame <= frames[-1]:
            frame = frames[-1] + 1
        frames.append(frame)
    # Rounding up collisions can push the tail past t; pull it back, keeping order.
    for k in range(len(frames) - 1, -1, -1):
        limit = t - (len(frames) - 1 - k)
        frames[k] = min(frames[k], limit)
    return frames


# ------------------------------------------------------------------------ evidence


@dataclass(frozen=True)
class Votes:
    """What one judge answer says about each track visible on its frame."""

    # Track id -> whether the track lies (mostly) inside the judge's mask.
    for_track: dict[int, bool]
    # The judge named nothing.
    none: bool
    # Share of the judge's mask covered by the tracks voted for; 1 if no mask.
    explained: float
    # Track id -> share of the track's mask inside the judge's mask.
    coverage: dict[int, float]


def vote(
    judge_mask: np.ndarray | None,
    tracks: dict[int, np.ndarray],
    coverage_threshold: float = 0.5,
) -> Votes:
    """Turn a judge's mask into a vote for or against each track.

    Coverage, not IoU, is used: a judge mask for "the two bears" covers both
    tracks, each only half of the mask.
    """
    if judge_mask is None or not judge_mask.any():
        return Votes({track_id: False for track_id in tracks}, True, 1.0, {t: 0.0 for t in tracks})
    coverage = {}
    for track_id, mask in tracks.items():
        area = int(mask.sum())
        coverage[track_id] = float((mask & judge_mask).sum() / area) if area else 0.0
    for_track = {track_id: share >= coverage_threshold for track_id, share in coverage.items()}
    voted = [tracks[track_id] for track_id, yes in for_track.items() if yes]
    covered = np.logical_or.reduce(voted) if voted else np.zeros_like(judge_mask)
    explained = float((covered & judge_mask).sum() / judge_mask.sum())
    return Votes(for_track, False, explained, coverage)


class EvidenceLedger:
    """Per-track evidence that the track is what the sentence refers to.

    Each track's score is a moving average of the votes it received, over the
    answers in which it was visible: score <- score + rate * (vote - score).
    A new track starts at 0, so one vote counts for less than several; older
    votes fade, so lasting new evidence can overturn old; a track out of sight
    keeps its score. The same is kept for "the sentence names nothing".

    `rate` is scaled per answer by its weight (see `DecisionConfig.novelty_weighting`).
    With a rate of 1 and `keep_unseen` off, only the latest answer counts: each
    answer overwrites the last, and tracks it did not see lose their score.
    """

    def __init__(self, rate: float = 0.35, keep_unseen: bool = True):
        if not 0.0 < rate <= 1.0:
            raise ValueError("rate must be in (0, 1]")
        self.rate = rate
        self.keep_unseen = keep_unseen
        self._scores: dict[int, float] = {}
        self._none = 0.0

    def add(self, votes: Votes, weight: float = 1.0) -> None:
        if not self.keep_unseen:
            for track_id in self._scores.keys() - votes.for_track.keys():
                self._scores[track_id] = 0.0
        step = self.rate * min(max(weight, 0.0), 1.0)
        for track_id, yes in votes.for_track.items():
            old = self._scores.get(track_id, 0.0)
            self._scores[track_id] = old + step * (float(yes) - old)
        self._none += step * (float(votes.none) - self._none)

    def score(self, track_id: int) -> float:
        return self._scores.get(track_id, 0.0)

    def none_score(self) -> float:
        return self._none

    def scores(self) -> dict[int, float]:
        return dict(self._scores)


# ------------------------------------------------------------------------ decision


@dataclass(frozen=True)
class DecisionConfig:
    # Frames between two regular questions to the judge.
    judge_interval: int = 8
    # Also ask on events: a new track, the target hidden or back, a jump in the
    # target's area, or an answer that points away from the target.
    event_triggers: bool = True
    # Fewest frames between two questions, whatever the events.
    min_gap: int = 2
    # A track lying at least this much inside the judge's mask gets a vote.
    coverage_threshold: float = 0.5
    # How fast evidence moves towards each new vote (1: each answer replaces the last).
    evidence_rate: float = 0.35
    # A track out of sight keeps its evidence until it is seen again.
    keep_hidden_evidence: bool = True
    # Weigh an answer by the share of frames it saw that the previous one had not,
    # so that asking again about the same frames adds little.
    novelty_weighting: bool = True
    # The leading set: tracks scoring at least `min_score` and within
    # `relative_lead` of the best score (several tracks for a plural sentence).
    min_score: float = 0.25
    relative_lead: float = 0.7
    # Judgements the same leader must hold, and its lead over the rest, to confirm.
    confirm_judgements: int = 3
    confirm_margin: float = 0.25
    # Judgements a challenger must lead in a row to replace a confirmed target,
    # each having seen at least `min_switch_novelty` new frames.
    switch_patience: int = 2
    min_switch_novelty: float = 0.3
    # Frames the target may stay hidden before it counts as lost.
    hidden_to_lost: int = 15
    # Relative change in the target's area that counts as a jump.
    area_jump: float = 0.5
    # If the judge's mask is mostly outside every track on two answers in a row,
    # output the judge's mask itself: the tracker may have missed the target.
    judge_fallback: bool = True
    explained_threshold: float = 0.3


@dataclass(frozen=True)
class FrameDecision:
    """The output of one frame, and the state that produced it."""

    frame_index: int
    # Tracks taken to be the referred objects; empty if none is.
    selected: tuple[int, ...]
    status: str
    # (H, W) output mask, or None if it is the union of the selected tracks.
    override_mask: np.ndarray | None
    # The judge answer used on this frame, if one was.
    judge_frame: int | None
    events: tuple[str, ...]
    hidden: bool
    lost: bool
    conflict: bool
    scores: dict[int, float]
    none_score: float


@dataclass
class _State:
    selected: frozenset = frozenset()
    status: str = UNDECIDED
    stable: int = 0
    challenger: frozenset | None = None
    challenger_count: int = 0
    leader: frozenset = frozenset()
    hidden_frames: int = 0
    last_judged_at: int | None = None
    last_judge_frame: int | None = None
    last_context: frozenset = frozenset()
    unmatched_streak: int = 0
    fallback_mask: np.ndarray | None = None
    seen_tracks: set = field(default_factory=set)
    area_history: list = field(default_factory=list)
    was_hidden: bool = False
    # The sets of tracks voted for by the latest answers.
    recent_yes: list = field(default_factory=list)
    was_conflict: bool = False


class OnlineDecider:
    """Decides, frame by frame, which tracks the sentence refers to."""

    def __init__(self, judge: JudgeSource, config: DecisionConfig | None = None):
        self.judge = judge
        self.config = config or DecisionConfig()
        self.ledger = EvidenceLedger(self.config.evidence_rate, self.config.keep_hidden_evidence)
        self.state = _State()

    def step(
        self,
        t: int,
        tracks: dict[int, np.ndarray],
        tracks_at: Callable[[int], dict[int, np.ndarray]],
    ) -> FrameDecision:
        """Decide frame t.

        Args:
            tracks: the masks of the tracks visible on frame t.
            tracks_at: the tracks visible on an earlier frame, to read a judge
                answer about that frame against.
        """
        config, state = self.config, self.state
        events, urgent = self._events(t, tracks)

        judge_frame = None
        if self._due(t, bool(events) or urgent):
            call = self.judge.latest(t)
            fresh = call is not None and (
                state.last_judge_frame is None or call.frame_index > state.last_judge_frame
            )
            if fresh:
                tracks_then = tracks if call.frame_index == t else tracks_at(call.frame_index)
                events += self._judge(call, tracks_then)
                state.last_judged_at = t
                judge_frame = call.frame_index

        visible = [track_id for track_id in state.selected if track_id in tracks]
        hidden = bool(state.selected) and not visible
        state.hidden_frames = state.hidden_frames + 1 if hidden else 0
        lost = state.hidden_frames >= config.hidden_to_lost

        override = state.fallback_mask if state.unmatched_streak >= 2 else None
        return FrameDecision(
            frame_index=t,
            selected=tuple(sorted(state.selected)),
            status=state.status,
            override_mask=override,
            judge_frame=judge_frame,
            events=tuple(events),
            hidden=hidden,
            lost=lost,
            conflict=state.leader != state.selected,
            scores=self.ledger.scores(),
            none_score=self.ledger.none_score(),
        )

    def inject(self, wrong: Sequence[int]) -> None:
        """Force a wrong confirmed target, to measure how the system recovers."""
        state = self.state
        state.selected = frozenset(wrong)
        state.status = CONFIRMED
        state.stable = self.config.confirm_judgements
        state.challenger, state.challenger_count = None, 0

    # -- internals

    def _events(self, t: int, tracks: dict[int, np.ndarray]) -> tuple[list[str], bool]:
        """Events on this frame, and whether the judge should be asked again soon."""
        state, config = self.state, self.config
        events = []
        new = set(tracks) - state.seen_tracks
        if new and state.seen_tracks:
            events.append("new track " + ",".join(str(i) for i in sorted(new)))
        state.seen_tracks |= set(tracks)

        if state.selected:
            visible = [i for i in state.selected if i in tracks]
            hidden = not visible
            if hidden and not state.was_hidden:
                events.append("target hidden")
            elif not hidden and state.was_hidden:
                events.append("target back")
            state.was_hidden = hidden
            if visible:
                area = sum(int(tracks[i].sum()) for i in visible)
                history = state.area_history[-5:]
                if history:
                    typical = float(np.median(history))
                    if typical > 0 and abs(area / typical - 1.0) > config.area_jump:
                        events.append("target area jump")
                state.area_history = (state.area_history + [area])[-10:]
        # While the evidence points away from the target, keep asking (urgent),
        # but log the disagreement once, when it starts.
        conflict = state.leader != state.selected and state.last_judged_at is not None
        if conflict and not state.was_conflict:
            events.append("evidence disagrees with target")
        state.was_conflict = conflict
        return events, conflict

    def _due(self, t: int, triggered: bool) -> bool:
        state, config = self.state, self.config
        if state.last_judged_at is None:
            return True
        since = t - state.last_judged_at
        if since >= config.judge_interval:
            return True
        return config.event_triggers and triggered and since >= config.min_gap

    def _judge(self, call: JudgeCall, tracks: dict[int, np.ndarray]) -> list[str]:
        config, state = self.config, self.state
        votes = vote(call.mask, tracks, config.coverage_threshold)
        context = frozenset(call.context)
        if config.novelty_weighting and state.last_context:
            weight = len(context - state.last_context) / max(len(context), 1)
        else:
            weight = 1.0
        state.last_context = context
        state.last_judge_frame = call.frame_index
        self.ledger.add(votes, weight)
        yes = frozenset(i for i, v in votes.for_track.items() if v)
        state.recent_yes = (state.recent_yes + [yes])[-3:]

        unmatched = not votes.none and votes.explained < config.explained_threshold
        state.unmatched_streak = state.unmatched_streak + 1 if unmatched else 0
        if config.judge_fallback and unmatched:
            state.fallback_mask = call.mask
        elif not unmatched:
            state.fallback_mask = None
        if not config.judge_fallback:
            state.unmatched_streak = 0

        # Tracks keep their evidence while hidden, so a target that is out of
        # sight on this answer's frame stays in the lead.
        scores = self.ledger.scores()
        leader = self._leader(scores)
        state.leader = leader
        events = [f"judged frame {call.frame_index}"]
        if state.unmatched_streak >= 2:
            events.append("judge mask outside all tracks")

        if state.status in (UNDECIDED, TENTATIVE):
            if leader == state.selected:
                state.stable += 1
            else:
                state.selected, state.stable = leader, 1
            only_candidate = len(state.seen_tracks) == 1 and leader == frozenset(state.seen_tracks)
            margin = self._margin(leader, tracks, scores)
            if only_candidate or (
                state.stable >= config.confirm_judgements and margin >= config.confirm_margin
            ):
                state.status = CONFIRMED
                events.append("confirm " + _describe(state.selected))
            else:
                state.status = TENTATIVE if state.stable >= 2 else UNDECIDED
            return events

        # Confirmed: only a lasting, fresh lead replaces the target.
        if leader == state.selected:
            state.challenger, state.challenger_count = None, 0
            return events
        lost = state.hidden_frames >= config.hidden_to_lost
        if not any(i in tracks for i in state.selected) and not lost:
            # The target is out of sight: that is no evidence it was wrong.
            return events
        if weight >= config.min_switch_novelty or lost:
            if leader == state.challenger:
                state.challenger_count += 1
            else:
                state.challenger, state.challenger_count = leader, 1
        needed = 1 if lost else config.switch_patience
        if state.challenger_count >= needed:
            events.append(f"switch {_describe(state.selected)} -> {_describe(leader)}")
            state.selected, state.status, state.stable = leader, TENTATIVE, 1
            state.challenger, state.challenger_count = None, 0
        return events

    def _leader(self, scores: dict[int, float]) -> frozenset:
        """The best-scoring track, with the tracks that share its lead.

        A second track joins only if it scores close to the best one *and* the
        judge has named the two together in a recent answer. Two tracks named
        one after the other are a hand-over from one target to another, not a
        plural target, and must not both be output.
        """
        config = self.config
        if not scores:
            return frozenset()
        best_id = max(scores, key=lambda i: (scores[i], -i))
        best = scores[best_id]
        if best < config.min_score or self.ledger.none_score() > best:
            return frozenset()
        together = [answer for answer in self.state.recent_yes if best_id in answer]
        leader = {best_id}
        for track_id, score in scores.items():
            close = score >= config.min_score and score >= config.relative_lead * best
            if close and any(track_id in answer for answer in together):
                leader.add(track_id)
        return frozenset(leader)

    def _margin(self, leader: frozenset, tracks: dict, scores: dict[int, float]) -> float:
        others = [scores.get(i, 0.0) for i in tracks if i not in leader]
        best_other = max(others, default=0.0)
        if leader:
            return min(scores.get(i, 0.0) for i in leader) - best_other
        return self.ledger.none_score() - best_other


def _describe(track_ids) -> str:
    return "[" + ",".join(str(i) for i in sorted(track_ids)) + "]" if track_ids else "[none]"


# ------------------------------------------------------------------------ variants

# Named settings compared in the experiments.
VARIANTS: dict[str, DecisionConfig] = {
    # The full system.
    "full": DecisionConfig(),
    # Re-ask the judge regularly, but let each answer replace the last.
    "overwrite": DecisionConfig(
        event_triggers=False,
        evidence_rate=1.0,
        keep_hidden_evidence=False,
        novelty_weighting=False,
        confirm_judgements=1,
        confirm_margin=0.0,
        switch_patience=1,
        min_switch_novelty=0.0,
        judge_fallback=False,
    ),
    # Ablations of the full system.
    "no_accumulation": DecisionConfig(
        evidence_rate=1.0, keep_hidden_evidence=False, novelty_weighting=False
    ),
    "no_triggers": DecisionConfig(event_triggers=False),
    "no_novelty": DecisionConfig(novelty_weighting=False),
    "no_fallback": DecisionConfig(judge_fallback=False),
}


def variant(name: str, **overrides) -> DecisionConfig:
    """A named setting, with some fields changed."""
    return replace(VARIANTS[name], **overrides)


def parse_overrides(pairs: Sequence[str]) -> dict:
    """Turn ["judge_interval=6", "event_triggers=false"] into typed DecisionConfig fields."""
    defaults = DecisionConfig()
    overrides = {}
    for pair in pairs:
        name, _, text = pair.partition("=")
        if not hasattr(defaults, name) or not text:
            raise ValueError(f"not a DecisionConfig field assignment: {pair!r}")
        kind = type(getattr(defaults, name))
        if kind is bool:
            if text.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{name} takes true or false, not {text!r}")
            overrides[name] = text.lower() in ("true", "1")
        else:
            overrides[name] = kind(text)
    return overrides


# -------------------------------------------------------------------------- runner


def run_decider(
    num_frames: int,
    tracks_at: Callable[[int], dict[int, np.ndarray]],
    judge: JudgeSource,
    config: DecisionConfig | None = None,
    inject_at: int | None = None,
) -> tuple[list[FrameDecision], int | None]:
    """Run the decision layer over a whole stream, one frame after another.

    Args:
        tracks_at: the masks of the tracks visible on a frame.
        inject_at: from this frame on, at the first frame where a target has
            been chosen and another track is visible, force that other track as
            a confirmed target (fault injection).

    Returns:
        The decision of every frame, and the frame where a fault was injected
        (None if none was).
    """
    decider = OnlineDecider(judge, config)
    decisions, injected = [], None
    for t in range(num_frames):
        tracks = tracks_at(t)
        if inject_at is not None and injected is None and t >= inject_at:
            others = [i for i in tracks if i not in decider.state.selected]
            if decider.state.selected and others:
                scores = decider.ledger.scores()
                wrong = min(others, key=lambda i: (scores.get(i, 0.0), i))
                decider.inject([wrong])
                injected = t
        decision = decider.step(t, tracks, tracks_at)
        if injected == t:
            decision = replace(decision, events=decision.events + ("fault injected",))
        decisions.append(decision)
    return decisions, injected


def output_mask(
    decision: FrameDecision, tracks: dict[int, np.ndarray], shape: tuple[int, int]
) -> np.ndarray:
    """The mask output on a frame: the judge's mask if it overrides, else the selected tracks."""
    if decision.override_mask is not None:
        return decision.override_mask
    mask = np.zeros(shape, dtype=bool)
    for track_id in decision.selected:
        if track_id in tracks:
            mask |= tracks[track_id]
    return mask
