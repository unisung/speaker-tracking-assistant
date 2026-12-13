"""Observe rendered bubble snapshots without changing attribution or display.

Call the monitor after a real render, with the same snapshot and render time.
Times retain the caller's absolute monotonic clock.  No speech text, images,
face features, or references to mutable caller dictionaries are retained.
"""

import math

from .identity_display import bubble_matches


def _number(value):
    """JSON has no representation for infinite or NaN diagnostic values."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _person(value):
    return None if value is None else int(value)


class BubbleVisibilityMonitor:
    """Return one event per caption/state transition, not one per frame.

    ``observe(bubbles, tracked, identities, now, tracking_age)`` accepts live
    dictionaries; ``tracked`` may also be a set of IDs.  It never attaches a
    caption or changes any input.  Visibility requires the renderer's tracking
    freshness check, membership in ``tracked``, and the existing bubble_matches
    guard unchanged.  Callers must use the same stale threshold as their UI.

    Hidden states, in precedence order, are expired, render_stale,
    track_missing, identity_pending, person_mismatch, and different_epoch.
    If an unexpired caption disappears from the bubble dictionary entirely,
    caption_removed records that fact without inventing a missing-face cause.

    New captions in the same state emit caption_updated.  Returning to visible
    for the *same* previously visible caption sets reappeared=True.  A caption
    initially withheld and later first shown is not a reappearance.  Only the
    current bubble keys are retained; an expired bubble still in the caller's
    snapshot keeps a compact tombstone to avoid repeated expiry events.
    """

    def __init__(self, stale_after_sec=.35):
        stale_after_sec = float(stale_after_sec)
        if not math.isfinite(stale_after_sec) or stale_after_sec < 0:
            raise ValueError("stale_after_sec must be finite and nonnegative")
        self.stale_after_sec = stale_after_sec
        self._previous = {}
        self._last_now = None

    def reset(self):
        """Start a separate render session without carrying prior captions."""
        self._previous.clear()
        self._last_now = None

    def _state(self, tid, bubble, tracked, identity, now, tracking_age):
        fresh = tracking_age <= self.stale_after_sec
        if fresh and tid in tracked and bubble_matches(bubble, identity, now):
            return "visible"
        if bubble["expires"] <= now:
            return "expired"
        if not fresh:
            return "render_stale"
        if tid not in tracked or (identity and not identity.get("visible", True)):
            return "track_missing"
        if not identity or bubble["person_id"] is None or identity.get("person_id") is None:
            return "identity_pending"
        if bubble["person_id"] != identity.get("person_id"):
            return "person_mismatch"
        return "different_epoch"

    @staticmethod
    def _caption(bubble):
        # The guard's required fields are preserved exactly for later expiry.
        return {"person_id": _person(bubble["person_id"]),
                "identity_status": (None if bubble.get("identity_status") is None
                                    else str(bubble["identity_status"])),
                **{key: float(bubble[key]) for key in
                   ("speech_start", "speech_end", "updated", "expires")}}

    @staticmethod
    def _key(caption):
        # Endpoint checks also distinguish two updates with a clock tie.
        return (caption["person_id"], caption["identity_status"],
                *(_number(caption[key]) for key in
                   ("updated", "speech_start", "speech_end")))

    @staticmethod
    def _event(tid, caption, state, previous, transition, reappeared,
               identity, now, tracking_age):
        return {
            "event": "bubble_visibility",
            "state": state,
            "visible": state == "visible",
            "previous_state": None if previous is None else previous["state"],
            "transition": transition,
            "reappeared": bool(reappeared),
            "render_at": _number(now),
            "track_id": int(tid),
            "person_id": caption["person_id"],
            "identity_status": caption["identity_status"],
            **{key: _number(caption[key]) for key in
               ("speech_start", "speech_end", "updated", "expires")},
            "previous_updated": (None if previous is None else
                                 _number(previous["caption"]["updated"])),
            "current_person_id": _person(identity.get("person_id")) if identity else None,
            "identity_visible": bool(identity.get("visible", True)) if identity else None,
            "visible_since": _number(identity.get("visible_since")) if identity else None,
            "tracking_age": _number(tracking_age),
        }

    def observe(self, bubbles, tracked, identities, now, tracking_age):
        """Describe only changes observed at this rendered snapshot.

        ``now`` must be finite and nondecreasing within a session.  Repeated
        timestamps are allowed.  Nonfinite diagnostic fields become JSON null;
        NaN tracking_age fails the same <= freshness check used by the renderer.
        """
        now, tracking_age = float(now), float(tracking_age)
        if not math.isfinite(now) or (self._last_now is not None and now < self._last_now):
            raise ValueError("render time must be finite and nondecreasing")
        tracked = set(tracked)
        events, current = [], {}
        for raw_tid, bubble in bubbles.items():
            tid = int(raw_tid)
            identity = identities.get(tid)
            caption = self._caption(bubble)
            key = self._key(caption)
            state = self._state(tid, bubble, tracked, identity, now, tracking_age)
            previous = self._previous.get(tid)
            same_caption = previous is not None and previous["key"] == key
            was_visible = same_caption and previous["ever_visible"]
            changed = previous is None or not same_caption or previous["state"] != state
            if changed:
                transition = ("initial" if previous is None else
                              "state_changed" if same_caption else "caption_updated")
                events.append(self._event(
                    tid, caption, state, previous, transition,
                    state == "visible" and was_visible and previous["state"] != "visible",
                    identity, now, tracking_age))
            current[tid] = {"caption": caption, "key": key, "state": state,
                            "ever_visible": bool(was_visible or state == "visible")}

        for tid, previous in self._previous.items():
            if tid in current:
                continue
            caption = previous["caption"]
            state = "expired" if caption["expires"] <= now else "caption_removed"
            if state != previous["state"]:
                events.append(self._event(tid, caption, state, previous, "removed", False,
                                          identities.get(tid), now, tracking_age))
        # Missing captions are purged, including expired tombstones.  Build the
        # new state separately so a rejected/incomplete input cannot partly alter
        # the preceding snapshot.
        self._previous = current
        self._last_now = now
        return events
