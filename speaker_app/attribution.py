"""Preserve supported speech intervals without assigning unsupported words.

ASD thresholds live in the caller's ``choose_fn``.  This module never changes
them, chooses a current face, or converts an unknown word by majority vote.
An accepted phrase keeps the existing fast path.  A withheld phrase can retain
stable, individually supported runs; gaps in evidence are not treated as words.
"""

import math

from .core import Decision
from .lip_tracking import sustained_lip_speaker


_MIN_RUN_SECONDS = .32  # Existing sustained-turn threshold, not a new calibration.
_LIP_REASONS = {"no_evidence", "low_coverage", "too_few_frames", "small_margin"}


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _decision_data(decision):
    if decision is None:
        return None
    return {
        "speaker_id": None if decision.speaker_id is None else int(decision.speaker_id),
        "reason": str(decision.reason),
        "score": _finite(decision.score),
        "margin": _finite(decision.margin),
        "coverage": _finite(decision.coverage),
        "agreement": _finite(decision.agreement),
    }


def _row(words, decision, logprob):
    return {
        "start": words[0][0],
        "end": words[-1][1],
        "text": "".join(word[2] for word in words).strip(),
        "decision": decision,
        "logprob": logprob,
    }


def _withheld(decision, reason):
    """Keep evaluated metrics while explicitly withholding a candidate ID."""
    return Decision(None, reason, decision.score, decision.margin,
                    decision.coverage, decision.agreement)


def _spoken_duration(words):
    """Count the union of word intervals; overlaps cannot inflate support."""
    intervals = sorted((float(word[0]), float(word[1])) for word in words
                       if word[1] > word[0])
    total = 0.0
    last_end = None
    for start, end in intervals:
        total += max(0.0, end - max(start, last_end if last_end is not None else start))
        last_end = end if last_end is None else max(last_end, end)
    return total


def attribute_phrase(words, choose_fn, logprob, lip_samples=(), diagnostics=None):
    """Return existing-style rows for a sequence of five-element word tuples.

    Each tuple is ``(start, end, text, evidence_start, evidence_end)`` on the
    caller's common clock.  ``choose_fn(a, b)`` returns an immutable Decision.
    Its thresholds and evidence source must be the same for phrase/run/word
    queries.  Inputs retain the caller's chronological word order.

    An individually supported run needs at least .32 seconds of nonduplicated
    spoken duration and a consistent ID for every word.  The run is evaluated
    again.  A matching result assigns that run.  If only run coverage fails,
    retain the original *individual word* intervals and Decisions: do not give
    unobserved gaps a fabricated phrase-level coverage or speaker assignment.
    Other conflicts remain withheld.  Short runs cannot promote a brief, noisy
    word-level choice into a confirmed turn.

    Optional lip fallback retains its existing opt-in purpose and reason gate.
    It must not override negative/conflicting ASD words, a stable ASD run, or a
    different individually supported candidate.  Unknown words are otherwise
    kept separate whenever some other interval is assigned.

    If supplied, ``diagnostics`` is updated with JSON-safe phrase, word, run and
    output records.  Nonfinite metrics become None in diagnostics only.  Normal
    rows still contain Decision objects and the original metrics for publishing.
    """
    words = list(words)
    debug = {
        "phrase_decision": None,
        "word_decisions": [],
        "word_decisions_evaluated": False,
        "run_decisions": [],
        "output_runs": [],
        "lip_fallback": {"attempted": False},
        "mode": "empty",
    }

    def finish(outputs, mode):
        # outputs retain source annotations separately from the public row API.
        if diagnostics is not None:
            debug["mode"] = mode
            debug["output_runs"] = [{
                "start": _finite(row["start"]),
                "end": _finite(row["end"]),
                "text": row["text"],
                "source": source,
                "decision": _decision_data(row["decision"]),
            } for row, source in outputs]
            diagnostics.update(debug)
        return [row for row, _ in outputs]

    if not words:
        return finish([], "empty")

    cache = {}

    def choose(start, end):
        key = (start, end)
        if key not in cache:
            cache[key] = choose_fn(start, end)
        return cache[key]

    phrase_decision = choose(words[0][3], words[-1][4])
    if diagnostics is not None:
        debug["phrase_decision"] = {
            "start": _finite(words[0][3]),
            "end": _finite(words[-1][4]),
            **_decision_data(phrase_decision),
        }
    if phrase_decision.speaker_id is not None:
        return finish([(_row(words, phrase_decision, logprob), "phrase_match")], "phrase_match")

    word_decisions = [choose(word[3], word[4]) for word in words]
    if diagnostics is not None:
        debug["word_decisions_evaluated"] = True
        debug["word_decisions"] = [{
            "index": index,
            "start": _finite(word[0]),
            "end": _finite(word[1]),
            "evidence_start": _finite(word[3]),
            "evidence_end": _finite(word[4]),
            "text": word[2],
            "decision": _decision_data(decision),
        } for index, (word, decision) in enumerate(zip(words, word_decisions))]

    runs = []
    for index, (word, decision) in enumerate(zip(words, word_decisions)):
        # Keep distinct unknown reasons distinguishable in partially assigned
        # output.  A known run must have the same ID for every individual word.
        key = (decision.speaker_id, decision.reason if decision.speaker_id is None else None)
        if runs and runs[-1]["key"] == key:
            runs[-1]["indices"].append(index)
        else:
            runs.append({"key": key, "indices": [index]})

    outputs = []
    assigned = False
    has_stable_asd_run = False
    for run in runs:
        indices = run["indices"]
        items = [words[index] for index in indices]
        candidate = run["key"][0]
        duration = _spoken_duration(items)
        run_decision = choose(items[0][3], items[-1][4])
        stable = candidate is not None and duration + 1e-9 >= _MIN_RUN_SECONDS
        has_stable_asd_run |= stable
        if candidate is None:
            decision = (run_decision if run_decision.speaker_id is None
                        else _withheld(run_decision, "unconfirmed_words"))
            outputs.append((_row(items, decision, logprob), "unknown_word_run"))
            action = "unknown_preserved"
        elif not stable:
            outputs.append((_row(items, _withheld(run_decision, "unconfirmed_turn"), logprob),
                            "run_withheld"))
            action = "withheld_short"
        elif run_decision.speaker_id == candidate:
            outputs.append((_row(items, run_decision, logprob), "run_match"))
            assigned = True
            action = "assigned_run"
        elif run_decision.speaker_id is None and run_decision.reason == "low_coverage":
            # Every retained token already has its own accepted decision.  Keep
            # those exact intervals and metrics; do not assign the missing gaps.
            outputs.extend((_row([words[index]], word_decisions[index], logprob), "supported_word")
                           for index in indices)
            assigned = True
            action = "assigned_word_intervals"
        else:
            decision = (run_decision if run_decision.speaker_id is None
                        else _withheld(run_decision, "run_conflict"))
            outputs.append((_row(items, decision, logprob), "run_withheld"))
            action = "withheld_conflict"
        if diagnostics is not None:
            debug["run_decisions"].append({
                "word_indices": indices,
                "candidate_id": None if candidate is None else int(candidate),
                "spoken_sec": _finite(duration),
                "decision": _decision_data(run_decision),
                "action": action,
            })

    if assigned:
        return finish(outputs, "supported_intervals")

    # Lip evidence is a separate, opt-in observation source, not a vote that
    # transfers unknown words to whichever ASD identity happened to win once.
    known_ids = {decision.speaker_id for decision in word_decisions
                 if decision.speaker_id is not None}
    unknown_reasons = {decision.reason for decision in word_decisions
                       if decision.speaker_id is None}
    lip_allowed = (not has_stable_asd_run and bool(lip_samples)
                   and phrase_decision.reason in _LIP_REASONS
                   and unknown_reasons.issubset(_LIP_REASONS)
                   and len(known_ids) <= 1)
    if lip_allowed:
        speaker, coverage = sustained_lip_speaker(lip_samples, words[0][0], words[-1][1])
        agrees = speaker is not None and (not known_ids or known_ids == {speaker})
        if diagnostics is not None:
            debug["lip_fallback"] = {
                "attempted": True,
                "speaker_id": None if speaker is None else int(speaker),
                "coverage": _finite(coverage),
                "accepted": agrees,
            }
        if agrees:
            decision = Decision(speaker, "lip_supported", coverage=coverage)
            return finish([(_row(words, decision, logprob), "lip_supported")], "lip_supported")

    # When nothing is supportable, preserve the original coherent sentence and
    # its phrase-level reason rather than flooding the UI with unknown tokens.
    return finish([(_row(words, phrase_decision, logprob), "phrase_withheld")], "phrase_withheld")
