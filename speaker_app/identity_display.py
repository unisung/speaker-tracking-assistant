"""Immutable identity labels shared by captions, logs and the live display.

ASD decisions always contain a short-lived *track* ID.  Resolve a person only
once, against the speech interval, before publishing the result.
"""


def identity_for_row(row, registry):
    track_id = row["decision"].speaker_id
    if track_id is None:
        return {"track_id": None, "person_id": None, "identity_status": "speaker_unknown"}
    if registry is None:
        return {"track_id": track_id, "person_id": track_id, "identity_status": "tracking_only"}
    person_id = registry.person_for_interval(track_id, row["start"], row["end"])
    return {"track_id": track_id, "person_id": person_id,
            "identity_status": "confirmed" if person_id is not None else "unconfirmed"}


def identity_label(person_id, track_id, *, korean=False):
    if person_id is not None:
        return f"Person {person_id}"
    if track_id is None:
        return "화자 미확인" if korean else "Unknown"
    return f"인물 확인 중 (Track {track_id})" if korean else f"Identifying (T{track_id})"


def bubble_matches(bubble, identity, now):
    """Never attach a delayed caption to a later appearance of the same track.

    Unconfirmed captions stay in the common caption area.  A confirmed caption
    must agree with the current person.  A caption is never moved from one
    track to another.
    """
    if not bubble or not identity or bubble["expires"] <= now:
        return False
    if not identity.get("visible", True):
        return False
    if bubble["person_id"] is None:
        return False
    if bubble["person_id"] != identity.get("person_id"):
        return False
    return bubble["speech_start"] >= identity.get("visible_since", float("-inf"))
