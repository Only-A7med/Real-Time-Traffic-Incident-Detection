"""Accident: a vehicle that has just stopped, scored by a classifier of its recent motion.

Hand thresholds on single cues (a hard stop, two boxes overlapping, a heading change)
did not hold up on new cameras: braking at a red light, a bus hiding a car and a car
turning at a junction each look like one of those cues. So the rule only decides *when*
to look and leaves the decision to a small gradient boosted trees classifier trained on
labelled crashes and on ordinary junction traffic (``evaluation.accident_model``).

Every ``step_s`` seconds, each vehicle that is slow now after moving in the last few
seconds becomes a candidate, and its window features (``accident_features``) are scored.
Trackers often lose a vehicle in the impact and start a new track for it once it is at
rest, so a new track that starts where another was just lost continues that track's
history.
A candidate whose probability reaches ``threshold`` raises an accident for itself and
its most overlapping neighbour, which lasts while it stays stopped.

Without a model file the rule raises nothing and says so once in the log.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from incident_detection.config import data_root
from incident_detection.events.accident_features import (
    FEATURES,
    CandidateSettings,
    candidate_features,
    continued,
    is_candidate,
)
from incident_detection.events.base import EventType, RuleSettings, RuleSignal, union_box
from incident_detection.events.kinematics import SlowTimer, centre_distance
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState

log = logging.getLogger(__name__)

MODEL_FILE = Path("models") / "accident_classifier.joblib"

# Rows of FEATURES in, accident probabilities out.
Scorer = Callable[[np.ndarray], np.ndarray]
# Called with (time, track, feature row, partner id) for every candidate scored.
Recorder = Callable[[float, TrackState, dict[str, float], int | None], None]


@dataclass(frozen=True)
class AccidentSettings(RuleSettings):
    debounce_s: float = 0.0
    end_grace_s: float = 5.0
    cooldown_s: float = 60.0
    threshold: float = 0.5
    # Boxes shorter than this fraction of the frame height are not scored: one pixel of
    # jitter on a 16 px car reads as a large change in speed.
    min_box_height: float = 0.0
    step_s: float = 0.5
    # Scoring steps in a row at or above the threshold before an accident is raised: a
    # crashed vehicle stays put and keeps its score, one noisy step does not.
    confirm_steps: int = 1
    # A raised accident lasts while its vehicle stays stopped, up to this long.
    hold_s: float = 30.0
    # Empty: models/accident_classifier.joblib under the data root.
    model_path: str = ""


def model_file(settings: AccidentSettings) -> Path:
    return Path(settings.model_path) if settings.model_path else data_root() / MODEL_FILE


def load_scorer(path: Path) -> Scorer | None:
    """The classifier saved by ``evaluation.accident_model``, or None if there is none."""
    if not path.is_file():
        log.warning("no accident model at %s: the accident rule raises nothing", path)
        return None
    import joblib

    bundle = joblib.load(path)
    if tuple(bundle["features"]) != FEATURES:
        raise ValueError(f"{path} was trained on other features: retrain it")
    model = bundle["model"]
    return lambda rows: model.predict_proba(rows)[:, 1]


@dataclass
class _Raised:
    key: str
    partner: int | None
    probability: float
    since: float


class AccidentRule:
    name: ClassVar[EventType] = "accident"

    def __init__(
        self,
        settings: AccidentSettings | None = None,
        scorer: Scorer | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        self.settings = settings or AccidentSettings()
        self.candidate = CandidateSettings()
        self.scorer = scorer if scorer is not None else load_scorer(model_file(self.settings))
        self.recorder = recorder
        self._slow = SlowTimer(self.candidate.slow_speed)
        self._next_step = float("-inf")
        self._raised: dict[int, _Raised] = {}
        self._hits: dict[int, int] = {}
        self._present: dict[int, TrackState] = {}
        self._lost: dict[int, TrackState] = {}
        # New track id -> the lost track it continues.
        self._parents: dict[int, TrackState] = {}

    def _follow(self, now: float, tracks: list[TrackState]) -> None:
        """Note lost tracks and give each new track the lost track it continues, if any."""
        c = self.candidate
        current = {t.track_id: t for t in tracks}
        for track_id, track in self._present.items():
            if track_id not in current:
                self._lost[track_id] = track
        self._lost = {i: t for i, t in self._lost.items() if now - t.last_seen <= c.stitch_s}
        for track_id, track in current.items():
            if track_id in self._present:
                continue
            reach = c.stitch_radius * max(track.height(), 1e-6)
            near = [
                lost
                for lost in self._lost.values()
                if lost.last_seen < track.first_seen and centre_distance(lost, track) <= reach
            ]
            if near:
                # A vehicle lost while moving is the better guess: in a crash it is
                # usually the one that hit something standing still.
                parent = min(
                    near,
                    key=lambda lost: (
                        lost.norm_speed(1.0) < c.moving_speed,
                        centre_distance(lost, track),
                    ),
                )
                self._parents[track_id] = parent
                del self._lost[parent.track_id]
        self._parents = {i: p for i, p in self._parents.items() if i in current}
        self._present = current

    def _view(self, track: TrackState) -> tuple[TrackState, float | None]:
        """The track as the classifier sees it, and the gap it was stitched across."""
        parent = self._parents.get(track.track_id)
        if parent is None or track.age > self.candidate.lookback_s:
            return track, None
        return continued(parent, track), track.first_seen - parent.last_seen

    def _score(self, now: float, tracks: list[TrackState], scene: Scene) -> None:
        s, c = self.settings, self.candidate
        min_height = s.min_box_height * scene.frame_size[1]
        found = []
        for track in tracks:
            if track.track_id in self._raised or track.height() < min_height:
                continue
            view, gap = self._view(track)
            if is_candidate(view, now, c):
                found.append((track, view, gap))
        scored = {track.track_id for track, _, _ in found}
        self._hits = {i: n for i, n in self._hits.items() if i in scored}
        if not found:
            return
        rows, partners = [], []
        for track, view, gap in found:
            row, partner = candidate_features(view, tracks, scene, now, self._slow, c, gap)
            rows.append(row)
            partners.append(partner)
            if self.recorder is not None:
                self.recorder(now, track, row, partner)
        if self.scorer is None:
            return
        matrix = np.array([[row[f] for f in FEATURES] for row in rows], dtype=float)
        probabilities = self.scorer(matrix)
        for (track, _, _), partner, p in zip(found, partners, probabilities, strict=True):
            if p < s.threshold:
                self._hits.pop(track.track_id, None)
                continue
            self._hits[track.track_id] = self._hits.get(track.track_id, 0) + 1
            if self._hits[track.track_id] >= s.confirm_steps:
                del self._hits[track.track_id]
                key = f"track:{track.track_id}@{now:.1f}"
                self._raised[track.track_id] = _Raised(key, partner, float(p), now)

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        self._slow.update(tracks)
        self._follow(now, tracks)
        if now >= self._next_step:
            self._next_step = now + s.step_s
            self._score(now, tracks, scene)
        by_id = {t.track_id: t for t in tracks}
        signals = []
        for track_id, raised in list(self._raised.items()):
            track = by_id.get(track_id)
            moving = track is not None and track.norm_speed(1.0) >= self.candidate.moving_speed
            if track is None or moving or now - raised.since > s.hold_s:
                del self._raised[track_id]
                continue
            involved = [track]
            if raised.partner is not None and raised.partner in by_id:
                involved.append(by_id[raised.partner])
            signals.append(
                RuleSignal(
                    event_type=self.name,
                    key=raised.key,
                    track_ids=tuple(sorted(t.track_id for t in involved)),
                    region=union_box([t.box for t in involved]),
                    confidence=round(raised.probability, 3),
                    details={
                        "probability": round(raised.probability, 3),
                        "partner": raised.partner,
                        "subject_box": [round(v, 1) for v in track.box],
                    },
                )
            )
        return signals
