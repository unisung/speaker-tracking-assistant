"""Timing, attribution, tracking and VAD helpers for the live-caption example.

No camera, microphone or neural model is opened here. These classes deliberately
keep missing evidence missing. Callers provide synchronization when sharing them
between worker threads. All timestamps use the same monotonic clock in seconds.
"""


import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


class TimedAudioBuffer:
    """Bounded, timestamped mono audio; a missing interval is never synthesized."""

    def __init__(self, sample_rate: int = 16000, keep_seconds: float = 45):
        if sample_rate <= 0 or keep_seconds <= 0:
            raise ValueError("sample_rate and keep_seconds must be positive")
        self.sample_rate = int(sample_rate)
        self.keep_seconds = float(keep_seconds)
        self._chunks = deque()
        self._latest_end = 0.0

    @property
    def latest_end(self) -> float:
        return self._latest_end

    def add(self, t0: float, samples: np.ndarray) -> None:
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim != 1 or not np.isfinite(data).all() or not math.isfinite(t0):
            raise ValueError("Audio must be finite, one-dimensional float samples")
        if not len(data):
            return
        t0 = float(t0)
        tolerance = 1.00001 / self.sample_rate
        if self._chunks:
            if abs(t0 - self._latest_end) <= tolerance:
                # ADC time conversion/rounding can move a boundary by one sample.
                t0 = self._latest_end
            elif t0 < self._latest_end:
                raise ValueError("Audio packets overlap or arrive out of timestamp order")
        self._chunks.append((t0, data.copy()))
        self._latest_end = t0 + len(data) / self.sample_rate
        cutoff = self._latest_end - self.keep_seconds
        while self._chunks:
            first_t, first_data = self._chunks[0]
            if first_t + len(first_data) / self.sample_rate <= cutoff:
                self._chunks.popleft()
                continue
            if first_t < cutoff:
                remove = int(math.floor((cutoff - first_t) * self.sample_rate))
                if remove:
                    self._chunks[0] = (
                        first_t + remove / self.sample_rate,
                        first_data[remove:].copy(),
                    )
            break

    def slice(self, start: float, end: float) -> Optional[np.ndarray]:
        """Return the requested samples, or None when any real samples are absent."""
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            return None
        count = int(round((end - start) * self.sample_rate))
        if count <= 0:
            return None
        result = np.empty(count, dtype=np.float32)
        filled = np.zeros(count, dtype=bool)
        for t0, data in self._chunks:
            chunk_end = t0 + len(data) / self.sample_rate
            if chunk_end <= start - 0.5 / self.sample_rate:
                continue
            if t0 >= end + 0.5 / self.sample_rate:
                break
            destination = int(round((t0 - start) * self.sample_rate))
            source_start = max(0, -destination)
            destination_start = max(0, destination)
            amount = min(len(data) - source_start, count - destination_start)
            if amount > 0:
                result[destination_start:destination_start + amount] = data[
                    source_start:source_start + amount
                ]
                filled[destination_start:destination_start + amount] = True
        return result if filled.all() else None


@dataclass(frozen=True)
class Decision:
    speaker_id: Optional[int]
    reason: str
    score: float = float("nan")
    margin: float = float("nan")
    coverage: float = 0.0
    agreement: float = 0.0


class ScoreTimeline:
    """Per-video-frame raw ASD logits, indexed by the time they describe.

    These logits are not calibrated speaking probabilities. Repeated inference
    through add() replaces a bin rather than counting it a second time. To retain
    committed evidence while backfilling gaps, select with missing_mask() first
    and add only those rows, under the same caller-held lock. A decision can be
    Unknown even when one face happens to be visible.
    """

    def __init__(self, fps: int = 25, keep_seconds: float = 90):
        if fps <= 0 or keep_seconds <= 0:
            raise ValueError("fps and keep_seconds must be positive")
        self.fps = int(fps)
        self.keep_seconds = float(keep_seconds)
        self._bins = {}
        self._latest_bin = None

    @property
    def latest_time(self) -> float:
        return 0.0 if self._latest_bin is None else (self._latest_bin + 1) / self.fps

    def _timestamp_keys(self, times):
        """Validate a complete request before converting to the shared bin grid."""
        try:
            times = np.asarray(times, dtype=float).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Score timestamps must be finite numbers") from exc
        if not np.isfinite(times).all():
            raise ValueError("Score timestamps must be finite")
        keys = []
        for timestamp in times:
            scaled = float(timestamp) * self.fps + 1e-8
            if not math.isfinite(scaled):
                raise ValueError("Score timestamp is outside the supported bin range")
            keys.append(math.floor(scaled))
        return times, keys

    def missing_mask(self, times) -> np.ndarray:
        """Select uncommitted bins, including holes before the current watermark.

        Nonempty bins contain finite evidence and are never selected. Missing
        bins and empty dictionaries (for example, an all-NaN observation) may be
        filled while they remain within the current retention interval. Timestamps
        before that interval are rejected so purged history cannot be resurrected.

        The result is a flat bool array aligned with add()'s flattened timestamps.
        An unsorted request is allowed; if several times name one missing bin,
        only its first occurrence is selected. The method does not mutate state.
        A caller applying more masks, such as candidate completeness, should pass
        eligible timestamps here; otherwise an ineligible first duplicate can
        intentionally suppress a later duplicate. Hold the caller's same lock
        across this read and the subsequent add() when using multiple threads.
        """
        times, keys = self._timestamp_keys(times)
        mask = np.zeros(len(times), dtype=bool)
        cutoff = (
            None if self._latest_bin is None else
            self._latest_bin - int(math.ceil(self.keep_seconds * self.fps)) + 1
        )
        seen = set()
        for index, key in enumerate(keys):
            if key in seen:
                continue
            seen.add(key)
            if cutoff is not None and key < cutoff:
                continue
            if not self._bins.get(key):
                mask[index] = True
        return mask

    def add(self, times, scores_by_id: dict) -> None:
        times, keys = self._timestamp_keys(times)
        scores = {}
        for speaker_id, values in scores_by_id.items():
            values = np.asarray(values, dtype=float).reshape(-1)
            if len(values) != len(times):
                raise ValueError("Each speaker requires one score per timestamp")
            scores[int(speaker_id)] = values
        for index, key in enumerate(keys):
            self._bins[key] = {
                speaker_id: float(values[index])
                for speaker_id, values in scores.items()
                if math.isfinite(float(values[index]))
            }
            self._latest_bin = key if self._latest_bin is None else max(self._latest_bin, key)
        if self._latest_bin is not None:
            cutoff = self._latest_bin - int(math.ceil(self.keep_seconds * self.fps)) + 1
            for key in list(self._bins):
                if key < cutoff:
                    del self._bins[key]

    def choose(
        self,
        start: float,
        end: float,
        min_score: float = 0.0,
        min_margin: float = 0.5,
        min_coverage: float = 0.60,
        min_agreement: float = 0.65,
        min_frames: int = 3,
    ) -> Decision:
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            return Decision(None, "invalid_interval")
        first = math.floor(start * self.fps + 1e-8)
        last = math.ceil(end * self.fps - 1e-8)
        rows = []
        for key in range(first, last):
            weight = max(0.0, min(end, (key + 1) / self.fps) - max(start, key / self.fps))
            if weight > 0:
                rows.append((self._bins.get(key, {}), weight))
        duration = end - start
        observed = [(scores, weight) for scores, weight in rows if scores]
        observed_duration = sum(weight for _, weight in observed)
        overall_coverage = observed_duration / duration
        if not observed:
            return Decision(None, "no_evidence")
        if len(observed) < min_frames:
            return Decision(None, "too_few_frames", coverage=overall_coverage)

        sums = Counter()
        weights = Counter()
        frame_counts = Counter()
        votes = Counter()
        vote_counts = Counter()
        margins = Counter()
        margin_weights = Counter()
        for scores, weight in observed:
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
            top_id, top_score = ranked[0]
            gap = top_score - ranked[1][1] if len(ranked) > 1 else float("inf")
            for speaker_id, score in scores.items():
                sums[speaker_id] += score * weight
                weights[speaker_id] += weight
                frame_counts[speaker_id] += 1
                other = max((s for sid, s in scores.items() if sid != speaker_id), default=None)
                if other is not None:
                    margins[speaker_id] += (score - other) * weight
                    margin_weights[speaker_id] += weight
            if top_score > min_score and gap >= min_margin:
                votes[top_id] += weight
                vote_counts[top_id] += 1

        means = {sid: sums[sid] / weights[sid] for sid in weights}
        best = max(means, key=means.get)
        if votes:
            best = max(votes, key=lambda sid: (votes[sid], means[sid]))
        score = means[best]
        margin = (
            margins[best] / margin_weights[best]
            if margin_weights[best] > 0 else float("inf")
        )
        coverage = weights[best] / duration
        agreement = votes[best] / observed_duration

        def result(reason, matched=False):
            return Decision(best if matched else None, reason, score, margin, coverage, agreement)

        if coverage + 1e-9 < min_coverage:
            return result("low_coverage")
        if frame_counts[best] < min_frames:
            return result("too_few_frames")
        if score <= min_score:
            return result("below_threshold")
        if not votes or vote_counts[best] < min_frames or margin < min_margin:
            return result("small_margin")
        # A word straddling a supported speaker transition is left unassigned.
        # Do not give a mixed turn to its majority speaker merely by averaging.
        significant = [
            sid for sid, weight in votes.items()
            if vote_counts[sid] >= 2 and weight + 1e-9 >= max(2 / self.fps, 0.15 * observed_duration)
        ]
        if len(significant) > 1:
            return result("speaker_change")
        if agreement + 1e-9 < min_agreement:
            return result("inconsistent_evidence")
        return result("matched", matched=True)


@dataclass
class _BoxState:
    box: np.ndarray
    velocity: np.ndarray
    last_seen: float


def _box_iou(a, b) -> float:
    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[2:], b[2:])
    intersection = float(np.prod(np.maximum(0.0, right - left)))
    area_a = float(np.prod(a[2:] - a[:2]))
    area_b = float(np.prod(b[2:] - b[:2]))
    return intersection / max(area_a + area_b - intersection, 1e-9)


class BoxTracker:
    """Geometric one-to-one tracking, not face recognition or biometric re-ID.

    Motion, IoU and size gates improve detector-order stability. Extended
    occlusion or people crossing can still change IDs; expired IDs are not reused.
    """

    def __init__(self, max_age: float = 0.8, reentry_age: float = 0.8):
        if max_age <= 0:
            raise ValueError("max_age must be positive")
        self.max_age = float(max_age)
        self.reentry_age = max(self.max_age, float(reentry_age))
        self._tracks = {}
        self._next_id = 1
        self._last_time = None

    def update(self, boxes, now: float) -> dict:
        if not math.isfinite(now):
            raise ValueError("Tracking time must be finite")
        if self._last_time is not None and now < self._last_time - 1e-8:
            raise ValueError("Tracking timestamps must increase")
        self._last_time = float(now)
        for sid in list(self._tracks):
            if now - self._tracks[sid].last_seen > self.reentry_age:
                del self._tracks[sid]
        detections = []
        for raw in boxes:
            box = np.asarray(raw[:4], dtype=float).copy()
            if len(box) == 4 and np.isfinite(box).all() and np.all(box[2:] > box[:2]):
                detections.append(box)
        if not detections:
            return {}

        ids = list(self._tracks)
        assignments = []
        if ids:
            costs = np.full((len(ids), len(detections)), 1e6, dtype=float)
            for row, sid in enumerate(ids):
                track = self._tracks[sid]
                dt = min(max(now - track.last_seen, 0.0), 0.35)
                returning = now - track.last_seen > self.max_age
                shift = np.zeros(2) if returning else track.velocity * dt
                predicted = track.box + np.tile(shift, 2)
                center = (predicted[:2] + predicted[2:]) / 2
                extent = predicted[2:] - predicted[:2]
                area = float(np.prod(extent))
                gate = max(60.0, 1.5 * float(np.linalg.norm(extent)))
                for col, box in enumerate(detections):
                    if returning and _box_iou(track.box, box) < .55:
                        continue
                    new_center = (box[:2] + box[2:]) / 2
                    distance = float(np.linalg.norm(new_center - center))
                    ratio = float(np.prod(box[2:] - box[:2])) / area
                    if distance > gate or not (1 / 2.8 <= ratio <= 2.8):
                        continue
                    costs[row, col] = (
                        0.55 * distance / gate
                        + 0.35 * (1 - _box_iou(predicted, box))
                        + 0.10 * abs(math.log(ratio))
                    )
            rows, cols = linear_sum_assignment(costs)
            assignments = [(ids[row], int(col)) for row, col in zip(rows, cols) if costs[row, col] < 1e5]

        result = {}
        used = set()
        for sid, col in assignments:
            track = self._tracks[sid]
            box = detections[col]
            old_center = (track.box[:2] + track.box[2:]) / 2
            new_center = (box[:2] + box[2:]) / 2
            dt = max(now - track.last_seen, 1e-3)
            velocity = np.clip((new_center - old_center) / dt, -1500.0, 1500.0)
            track.velocity = 0.65 * track.velocity + 0.35 * velocity
            track.box = box
            track.last_seen = float(now)
            result[sid] = tuple(map(float, box))
            used.add(col)
        for col, box in enumerate(detections):
            if col in used:
                continue
            sid = self._next_id
            self._next_id += 1
            self._tracks[sid] = _BoxState(box, np.zeros(2, dtype=float), float(now))
            result[sid] = tuple(map(float, box))
        return result


@dataclass(frozen=True)
class Utterance:
    start: float
    end: float
    pcm: bytes
    voiced_intervals: list
    reason: str
    emit_after: float


@dataclass(frozen=True)
class _VadFrame:
    start: float
    pcm: bytes
    voiced: bool


class VadSegmenter:
    """Segment fixed PCM frames while retaining time and pre-roll.

    is_speech is supplied by the caller's VAD. Hard duration splits retain a
    small overlap for ASR context; emit_after marks text already emitted. Drop
    words wholly before that boundary. Partial words at a split remain approximate.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        pre_roll_sec: float = 0.30,
        start_window: int = 5,
        start_hits: int = 3,
        end_silence_sec: float = 0.60,
        min_speech_sec: float = 0.08,
        max_utterance_sec: float = 12,
    ):
        if sample_rate <= 0 or frame_ms <= 0 or start_window < 1:
            raise ValueError("Invalid VAD framing")
        if not 1 <= start_hits <= start_window:
            raise ValueError("start_hits must be within start_window")
        self.sample_rate = int(sample_rate)
        self.frame_seconds = frame_ms / 1000
        self.frame_samples = int(round(sample_rate * self.frame_seconds))
        if abs(self.frame_samples / sample_rate - self.frame_seconds) > 1e-9:
            raise ValueError("frame_ms must represent an integer number of samples")
        if end_silence_sec <= 0 or min_speech_sec < 0 or max_utterance_sec <= self.frame_seconds * start_window:
            raise ValueError("Invalid VAD durations")
        self.start_window = int(start_window)
        self.start_hits = int(start_hits)
        self.min_speech_sec = float(min_speech_sec)
        self.max_utterance_sec = float(max_utterance_sec)
        self._pre_frames = max(start_window, int(math.ceil(pre_roll_sec / self.frame_seconds)))
        self._silence_frames = int(math.ceil(end_silence_sec / self.frame_seconds - 1e-9))
        self._overlap_frames = min(self._pre_frames, max(1, int(max_utterance_sec / self.frame_seconds) // 4))
        self._pending = deque(maxlen=self._pre_frames)
        self._active = []
        self._silent = 0
        self._emit_after = 0.0
        self._last_end = None

    @property
    def active(self) -> bool:
        return bool(self._active)

    def _make(self, reason: str) -> Optional[Utterance]:
        if not self._active:
            return None
        intervals = []
        tolerance = 1.00001 / self.sample_rate
        for frame in self._active:
            if not frame.voiced:
                continue
            end = frame.start + self.frame_seconds
            if intervals and frame.start - intervals[-1][1] <= tolerance:
                intervals[-1] = (intervals[-1][0], end)
            else:
                intervals.append((frame.start, end))
        new_voiced_duration = sum(max(0.0, end - max(start, self._emit_after)) for start, end in intervals)
        if new_voiced_duration + 1e-9 < self.min_speech_sec:
            return None
        return Utterance(
            start=self._active[0].start,
            end=self._active[-1].start + self.frame_seconds,
            pcm=b"".join(frame.pcm for frame in self._active),
            voiced_intervals=intervals,
            reason=reason,
            emit_after=self._emit_after,
        )

    def _finish(self, reason: str, retain_silence: bool = False) -> list:
        result = self._make(reason)
        # Keep only trailing silence as the next pre-roll. With a caller-supplied
        # short endpoint, retaining the previous voiced part would duplicate it.
        tail = []
        if retain_silence:
            for frame in reversed(self._active[-self._pre_frames:]):
                if frame.voiced:
                    break
                tail.append(frame)
            tail.reverse()
        self._active = []
        self._pending.clear()
        self._pending.extend(tail)
        self._silent = 0
        return [] if result is None else [result]

    def feed(self, t0: float, pcm: bytes, is_speech: bool) -> list:
        if len(pcm) != self.frame_samples * 2:
            raise ValueError("VAD needs exactly one signed 16-bit mono PCM frame")
        if not math.isfinite(t0):
            raise ValueError("VAD timestamp must be finite")
        t0 = float(t0)
        emitted = []
        if self._last_end is not None:
            delta = t0 - self._last_end
            if abs(delta) <= 1.00001 / self.sample_rate:
                t0 = self._last_end
            else:
                emitted.extend(self._finish("audio_gap"))
                self._pending.clear()
        self._last_end = t0 + self.frame_seconds
        frame = _VadFrame(t0, bytes(pcm), bool(is_speech))

        if not self._active:
            self._pending.append(frame)
            recent = list(self._pending)[-self.start_window:]
            if sum(item.voiced for item in recent) >= self.start_hits:
                self._active = list(self._pending)
                self._pending.clear()
                self._emit_after = self._active[0].start
                self._silent = 0
                for previous in reversed(self._active):
                    if previous.voiced:
                        break
                    self._silent += 1
        else:
            self._active.append(frame)
            self._silent = 0 if frame.voiced else self._silent + 1

        if self._active:
            if self._silent >= self._silence_frames:
                emitted.extend(self._finish("silence", retain_silence=True))
            elif self._active[-1].start + self.frame_seconds - self._active[0].start >= self.max_utterance_sec - 1e-8:
                result = self._make("max_duration")
                if result is not None:
                    emitted.append(result)
                split_end = self._active[-1].start + self.frame_seconds
                self._active = self._active[-self._overlap_frames:]
                self._emit_after = split_end
        return emitted

    def flush(self) -> list:
        emitted = self._finish("flush")
        self._last_end = None
        return emitted
