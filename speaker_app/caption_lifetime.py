"""Start a still-valid face caption's reading window on its first display.

This does not assign a person or make an ineligible bubble visible.  The caller
must apply the returned mapping to the latest live state under its existing
lock, then render that same snapshot.  No input dictionary is mutated here.
"""

import math

from .identity_display import bubble_matches


def start_visible_bubble_lifetimes(bubbles, tracked, identities, now, seconds,
                                   tracking_age, stale_after_sec=.35):
    """Return ``(new_bubbles, events)`` with eligible lifetimes started once.

    Only a bubble without first_display_at, whose *existing* deadline is still
    in the future, may start.  It must belong to a tracked face, pass the same
    freshness check as the renderer, and pass bubble_matches unchanged.  A
    returning face in a later visibility epoch, a different or unconfirmed
    person, or an already expired caption cannot obtain an extension.

    first_display_at is set to now; original_expires saves the existing
    deadline; expires becomes max(existing deadline, now + seconds).  Later
    hides/reappearances do not restart that timer.  A newly published caption
    on the same track must have its own first_display_at=None.

    Times are absolute values on the caller's shared monotonic clock.  Events
    contain identifiers and times only, never speech text.  The returned outer
    mapping is always new; only changed bubble dictionaries are copied.
    """
    now, seconds = float(now), float(seconds)
    tracking_age, stale_after_sec = float(tracking_age), float(stale_after_sec)
    if not math.isfinite(now):
        raise ValueError("now must be finite")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    if not math.isfinite(stale_after_sec) or stale_after_sec < 0:
        raise ValueError("stale_after_sec must be finite and nonnegative")
    deadline = now + seconds
    if not math.isfinite(deadline):
        raise ValueError("display deadline must be finite")

    result, events = dict(bubbles), []
    # NaN, like +inf, fails the renderer's <= freshness check.
    if not tracking_age <= stale_after_sec:
        return result, events
    tracked = set(tracked)
    for tid, bubble in bubbles.items():
        if bubble.get("first_display_at") is not None or tid not in tracked:
            continue
        previous_expires = float(bubble["expires"])
        updated = float(bubble["updated"])
        if (not math.isfinite(previous_expires) or not math.isfinite(updated)
                or previous_expires <= now):
            continue
        if not bubble_matches(bubble, identities.get(tid), now):
            continue
        expires = max(previous_expires, deadline)
        result[tid] = dict(bubble, first_display_at=now,
                           original_expires=previous_expires, expires=expires)
        events.append({"event": "bubble_lifetime_started",
                       "track_id": int(tid), "person_id": int(bubble["person_id"]),
                       "updated": updated, "first_display_at": now,
                       "previous_expires": previous_expires, "expires": expires})
    return result, events
