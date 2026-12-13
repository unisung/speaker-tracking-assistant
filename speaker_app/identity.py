"""Conservative, session-local person identity for independently lived tracks.

The caller supplies quality-filtered face embeddings, not TalkNet scores.  This
module neither opens devices nor persists biometric data.  All times must use the
same monotonic clock; callers provide their own thread synchronization.

Thresholds below are initial configuration values, not measured accuracy claims.
Missing evidence remains pending.  A geometric track returning after *any*
observed absence must be confirmed again before it inherits a person identity.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import operator

import numpy as np


_EPS = 1e-9


@dataclass
class _Binding:
    start: float
    person_id: int
    end: float | None = None


@dataclass
class _Track:
    track_id: int
    first_seen: float
    last_seen: float
    visible_since: float
    visible: bool = True
    missing_since: float | None = None
    person_id: int | None = None
    status: str = "pending"
    reason: str = "awaiting_features"
    last_feature_at: float | None = None
    last_result_at: float | None = None
    last_similarity: float | None = None
    score_margin: float | None = None
    candidate_kind: str | None = None
    candidate_person_id: int | None = None
    candidate_vectors: list = field(default_factory=list)
    gallery_vectors: list = field(default_factory=list)
    bindings: list = field(default_factory=list)


@dataclass
class _Person:
    person_id: int
    anchor: np.ndarray
    prototypes: deque
    created_at: float
    last_active_at: float
    inactive_since: float | None = None


class PersonRegistry:
    """Keep stable person IDs separate from ephemeral geometric track IDs.

    ``observe`` receives *all* currently visible track IDs for every video frame.
    ``update`` receives independent, quality-approved embeddings sampled at
    ``observed_at``.  Repeated timestamps never count as extra confirmations.

    Similarities below ``similarity_threshold - ambiguity_margin`` may support a
    new identity.  The intervening band is deliberately unresolved.  Existing
    candidates also require a sufficient top-one/top-two gap, and simultaneous
    claims to the same person are subject to a cross-track margin.

    ``retention_sec=0`` retains inactive people for this process/session.  A
    positive retention interval starts when a person's *last active binding*
    ends; unrelated frames never refresh it.  Track histories are independently
    retained for ``history_sec`` so old speech cannot inherit a later identity.

    ``needs_features`` requests periodic verification of assigned tracks as well
    as pending tracks.  Encoding pending tracks alone cannot detect a person
    changing underneath an uninterrupted geometric track.

    ``max_feature_age_sec=0`` disables an additional wall-age limit.  Visibility
    epochs, observation bounds, duplicate/out-of-order results and clock order
    are always checked.  Upstream quality checks remain essential: a finite,
    normalized vector by itself does not establish face-image quality.
    """

    def __init__(
        self,
        similarity_threshold: float = .50,
        ambiguity_margin: float = .08,
        confirmations: int = 2,
        retention_sec: float = 0.0,
        max_prototypes: int = 5,
        *,
        history_sec: float = 120.0,
        verify_interval_sec: float = 1.0,
        max_feature_age_sec: float = 0.0,
    ):
        values = (similarity_threshold, ambiguity_margin, retention_sec,
                  history_sec, verify_interval_sec, max_feature_age_sec)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Identity configuration must be finite")
        if not -1 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between -1 and 1")
        if not 0 <= ambiguity_margin <= 2:
            raise ValueError("ambiguity_margin must be between 0 and 2")
        if retention_sec < 0 or history_sec <= 0 or verify_interval_sec < 0 or max_feature_age_sec < 0:
            raise ValueError("Invalid identity retention or verification interval")
        for name, value in (("confirmations", confirmations), ("max_prototypes", max_prototypes)):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.similarity_threshold = float(similarity_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.confirmations = int(confirmations)
        self.retention_sec = float(retention_sec)
        self.max_prototypes = int(max_prototypes)
        self.history_sec = float(history_sec)
        self.verify_interval_sec = float(verify_interval_sec)
        self.max_feature_age_sec = float(max_feature_age_sec)
        self._tracks = {}
        self._people = {}
        self._next_person_id = 1
        self._highest_track_id = -1
        self._feature_dim = None
        self._last_observe = None
        self._clock = None
        self._events = []

    @staticmethod
    def _track_id(value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("track IDs must be nonnegative integers")
        try:
            value = operator.index(value)
        except TypeError as exc:
            raise ValueError("track IDs must be nonnegative integers") from exc
        if value < 0:
            raise ValueError("track IDs must be nonnegative integers")
        return int(value)

    @staticmethod
    def _time(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Identity timestamps must be finite")
        return value

    def _event(self, name, now, **fields):
        self._events.append({"event": name, "time": float(now), **fields})

    @staticmethod
    def _reset_candidate(track):
        track.candidate_kind = None
        track.candidate_person_id = None
        track.candidate_vectors.clear()

    def _hold(self, track, reason):
        self._reset_candidate(track)
        track.gallery_vectors.clear()
        track.status = "pending"
        track.reason = reason

    def _unbind(self, track, at, reason):
        person_id = track.person_id
        if person_id is not None:
            for binding in reversed(track.bindings):
                if binding.end is None:
                    binding.end = max(binding.start, float(at))
                    break
            person = self._people.get(person_id)
            if person is not None:
                person.inactive_since = float(at)
            self._event("person_unbound", at, track_id=track.track_id,
                        person_id=person_id, reason=reason)
        track.person_id = None
        self._hold(track, reason)

    def _cleanup(self, now):
        if self.retention_sec > 0:
            expired = [pid for pid, person in self._people.items()
                       if person.inactive_since is not None
                       and now - person.inactive_since >= self.retention_sec]
            for pid in expired:
                del self._people[pid]
                self._event("person_expired", now, person_id=pid)
            if expired:
                for track in self._tracks.values():
                    if track.candidate_person_id in expired:
                        self._hold(track, "candidate_expired")
        cutoff = now - self.history_sec
        for tid, track in list(self._tracks.items()):
            track.bindings[:] = [binding for binding in track.bindings
                                 if binding.end is None or binding.end > cutoff]
            if not track.visible and track.missing_since is not None and track.missing_since <= cutoff:
                del self._tracks[tid]
                self._event("track_history_expired", now, track_id=tid)

    def observe(self, track_ids, now):
        """Observe a full visible-ID set; an absence closes its binding at now."""
        now = self._time(now)
        if self._clock is not None and now < self._clock:
            raise ValueError("Identity observation timestamps must not go backwards")
        ids = {self._track_id(tid) for tid in track_ids}
        # A tracker may return a known lost ID, but must not recycle a retired ID.
        for tid in ids:
            if tid not in self._tracks and tid <= self._highest_track_id:
                raise ValueError("track IDs must increase and must not be reused")
        self._clock = now
        self._last_observe = now
        for tid, track in list(self._tracks.items()):
            if track.visible and tid not in ids:
                self._unbind(track, now, "not_visible")
                track.visible = False
                track.missing_since = now
                track.status = "inactive"
                self._event("track_missing", now, track_id=tid)
        for tid in sorted(ids):
            track = self._tracks.get(tid)
            if track is None:
                track = _Track(tid, now, now, now)
                self._tracks[tid] = track
                self._event("track_started", now, track_id=tid)
            elif not track.visible:
                track.visible = True
                track.visible_since = now
                track.missing_since = None
                track.last_feature_at = None
                track.last_result_at = None
                track.last_similarity = None
                track.score_margin = None
                self._hold(track, "reappearance_requires_features")
                self._event("track_returned", now, track_id=tid)
            track.last_seen = now
        if ids:
            self._highest_track_id = max(self._highest_track_id, max(ids))
        self._cleanup(now)

    def needs_features(self, track_id, now):
        """True for pending tracks and assigned tracks due for verification."""
        now = self._time(now)
        track = self._tracks.get(self._track_id(track_id))
        if track is None or not track.visible:
            return False
        if self._last_observe is not None and now < self._last_observe:
            return False
        return (track.person_id is None or track.last_feature_at is None
                or now - track.last_feature_at >= self.verify_interval_sec)

    def _normalize(self, value):
        try:
            vector = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            return None
        # Scaling before normalization avoids overflow from large finite values.
        scale = float(np.max(np.abs(vector)))
        if scale <= 0:
            return None
        vector = vector / scale
        length = float(np.linalg.norm(vector))
        if not math.isfinite(length) or length <= 0:
            return None
        if self._feature_dim is not None and len(vector) != self._feature_dim:
            return None
        return (vector / length).astype(np.float64)

    def _rank(self, vector):
        ranked = []
        for pid, person in self._people.items():
            score = max(float(np.dot(vector, prototype))
                        for prototype in (person.anchor, *person.prototypes))
            ranked.append((pid, float(np.clip(score, -1.0, 1.0))))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        if not ranked:
            return None, None, None
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
        return ranked[0][0], ranked[0][1], margin

    def _clear_match(self, score, margin):
        return (score is not None and score + _EPS >= self.similarity_threshold
                and (margin is None or margin + _EPS >= self.ambiguity_margin))

    def _add_gallery(self, person, vectors):
        # The enrollment anchor is never replaced: do not allow chained updates
        # to drift into an identity that no longer resembles enrollment evidence.
        for vector in vectors:
            if float(np.dot(person.anchor, vector)) + _EPS < self.similarity_threshold:
                continue
            if any(np.allclose(vector, p, rtol=0, atol=1e-8) for p in person.prototypes):
                continue
            person.prototypes.append(vector.copy())

    def _candidate(self, track, kind, person_id, vector):
        same = track.candidate_kind == kind and track.candidate_person_id == person_id
        consistent = (not track.candidate_vectors
                      or float(np.dot(track.candidate_vectors[0], vector)) + _EPS >= self.similarity_threshold)
        if not same or not consistent:
            self._reset_candidate(track)
            track.candidate_kind = kind
            track.candidate_person_id = person_id
        track.candidate_vectors.append(vector.copy())
        track.status = "pending"
        track.reason = "confirming_existing_person" if kind == "existing" else "confirming_new_person"
        return len(track.candidate_vectors) >= self.confirmations

    def _bind(self, track, person_id, observed_at, status):
        if any(other.visible and other.person_id == person_id and other.track_id != track.track_id
               for other in self._tracks.values()):
            self._hold(track, "person_already_active")
            return
        person = self._people[person_id]
        track.person_id = person_id
        track.status = status
        track.reason = "confirmed"
        track.bindings.append(_Binding(float(observed_at), person_id))
        person.inactive_since = None
        person.last_active_at = float(observed_at)
        # Reentry must be verified again before it can modify an existing gallery.
        self._reset_candidate(track)
        track.gallery_vectors.clear()
        self._event("person_bound", observed_at, track_id=track.track_id,
                    person_id=person_id, status=status,
                    similarity=track.last_similarity, margin=track.score_margin)

    def update(self, features_by_tid, observed_at, now=None):
        """Apply one embedding batch; reject stale results without resurrecting IDs.

        ``now`` is result-receipt time, defaulting to the capture time.  Async
        callers must supply it explicitly, after calling observe for that frame.
        Returns nothing; use snapshot/person_for_track and pop_events to inspect.
        """
        observed_at = self._time(observed_at)
        now = observed_at if now is None else self._time(now)
        if (self._last_observe is None or now < self._last_observe
                or (self._clock is not None and now < self._clock)
                or observed_at > now):
            self._event("identity_result_rejected", now, reason="invalid_result_time",
                        observed_at=observed_at)
            return
        self._clock = now
        self._cleanup(now)
        valid = {}
        for raw_tid, value in features_by_tid.items():
            tid = self._track_id(raw_tid)
            track = self._tracks.get(tid)
            reason = None
            if track is None or not track.visible:
                reason = "track_not_visible"
            elif observed_at < track.visible_since or observed_at > track.last_seen:
                reason = "outside_visibility_epoch"
            elif track.last_result_at is not None and observed_at <= track.last_result_at:
                reason = "duplicate_or_out_of_order"
            elif self.max_feature_age_sec > 0 and now - observed_at > self.max_feature_age_sec:
                reason = "feature_too_old"
            # Even an invalid vector marks that capture result as consumed.  An
            # older valid result arriving later must not become fresh evidence.
            if reason is None:
                track.last_result_at = observed_at
            vector = None if reason else self._normalize(value)
            if reason is None and vector is None:
                reason = "invalid_feature"
            if reason:
                self._event("identity_result_rejected", now, track_id=tid,
                            observed_at=observed_at, reason=reason)
                continue
            if self._feature_dim is None:
                self._feature_dim = len(vector)
            track.last_feature_at = observed_at
            valid[tid] = vector
        if not valid:
            return

        # Rank against the pre-batch gallery: no enrollment from this batch is
        # allowed to alter the meaning of another row halfway through matching.
        ranks = {tid: self._rank(vector) for tid, vector in valid.items()}
        pending = {}
        for tid, vector in valid.items():
            track = self._tracks[tid]
            pid, score, margin = ranks[tid]
            track.last_similarity = score
            track.score_margin = margin
            if track.person_id is not None:
                if pid == track.person_id and self._clear_match(score, margin):
                    track.reason = "confirmed"
                    person = self._people[pid]
                    person.last_active_at = observed_at
                    track.gallery_vectors.append(vector.copy())
                    if len(track.gallery_vectors) >= self.confirmations:
                        self._add_gallery(person, track.gallery_vectors)
                        track.gallery_vectors.clear()
                    continue
                self._unbind(track, observed_at, "appearance_requires_reverification")
            pending[tid] = vector

        active_owners = {track.person_id: track.track_id for track in self._tracks.values()
                         if track.visible and track.person_id is not None}
        existing_claims = defaultdict(list)
        new_claims = {}
        for tid, vector in pending.items():
            track = self._tracks[tid]
            pid, score, margin = ranks[tid]
            if self._clear_match(score, margin):
                if pid in active_owners:
                    self._hold(track, "person_already_active")
                else:
                    existing_claims[pid].append((tid, score))
            elif score is None or score < self.similarity_threshold - self.ambiguity_margin - _EPS:
                new_claims[tid] = vector
            else:
                self._hold(track, "ambiguous_identity")

        accepted = []
        for pid, claims in existing_claims.items():
            claims.sort(key=lambda claim: (-claim[1], claim[0]))
            clear_winner = (len(claims) == 1
                            or claims[0][1] - claims[1][1] + _EPS >= self.ambiguity_margin)
            for index, (tid, _) in enumerate(claims):
                if clear_winner and index == 0:
                    accepted.append((tid, "existing", pid, pending[tid]))
                else:
                    self._hold(self._tracks[tid], "competing_track_claims")

        # With no existing gallery, duplicate/lookalike new tracks must not each
        # manufacture a new person merely because there is no candidate yet.
        blocked_new = set()
        new_ids = sorted(new_claims)
        novelty_boundary = self.similarity_threshold - self.ambiguity_margin
        for index, tid in enumerate(new_ids):
            for other_tid in new_ids[index + 1:]:
                if float(np.dot(new_claims[tid], new_claims[other_tid])) + _EPS >= novelty_boundary:
                    blocked_new.update((tid, other_tid))
        for tid in new_ids:
            if tid in blocked_new:
                self._hold(self._tracks[tid], "ambiguous_new_tracks")
            else:
                accepted.append((tid, "new", None, new_claims[tid]))

        for tid, kind, pid, vector in accepted:
            track = self._tracks[tid]
            if not self._candidate(track, kind, pid, vector):
                continue
            if kind == "new":
                pid = self._next_person_id
                self._next_person_id += 1
                person = _Person(pid, track.candidate_vectors[0].copy(),
                                 deque(maxlen=self.max_prototypes), observed_at, observed_at)
                self._add_gallery(person, track.candidate_vectors)
                self._people[pid] = person
                self._bind(track, pid, observed_at, "new")
            else:
                self._bind(track, pid, observed_at, "reidentified")

    def person_for_track(self, track_id, at=None):
        """Return the current confirmed person, or the binding at a past time."""
        track = self._tracks.get(self._track_id(track_id))
        if track is None:
            return None
        if at is None:
            return track.person_id if track.visible else None
        at = self._time(at)
        for binding in reversed(track.bindings):
            if binding.start <= at and (binding.end is None or at < binding.end):
                return binding.person_id
        return None

    def person_for_interval(self, track_id, start, end):
        """Return a person only if one binding covers the entire [start, end).

        A current binding is open-ended until the next observation of absence or
        contradicting valid appearance evidence.  Separate visibility epochs are
        never joined even when both ultimately identify the same person.
        """
        start, end = self._time(start), self._time(end)
        if end <= start:
            return None
        track = self._tracks.get(self._track_id(track_id))
        if track is None:
            return None
        for binding in reversed(track.bindings):
            if binding.start <= start and (binding.end is None or end <= binding.end):
                return binding.person_id
        return None

    def snapshot(self):
        """Return JSON-serializable track state without embedding vectors."""
        return {tid: {
            "person_id": track.person_id if track.visible else None,
            "status": track.status,
            "reason": track.reason,
            "visible": track.visible,
            "visible_since": track.visible_since,
            "first_seen": track.first_seen,
            "last_seen": track.last_seen,
            "missing_since": track.missing_since,
            "last_feature_at": track.last_feature_at,
            "last_result_at": track.last_result_at,
            "similarity": track.last_similarity,
            "margin": track.score_margin,
            "candidate_person_id": track.candidate_person_id,
            "candidate_count": len(track.candidate_vectors),
            "history_count": len(track.bindings),
        } for tid, track in self._tracks.items()}

    def pop_events(self):
        """Drain diagnostic events; values are JSON serializable, with no vectors."""
        events, self._events = self._events, []
        return events
