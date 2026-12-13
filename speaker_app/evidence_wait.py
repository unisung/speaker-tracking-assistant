"""Bounded attribution retries for ASD evidence that has not arrived yet.

An ASD processing watermark is not a coverage guarantee: a processed window
can have been skipped.  This helper keeps the original total wait budget and
re-evaluates attribution only when missing evidence has an observed face
candidate.  It never changes model scores, thresholds, candidate completeness,
or person identities.
"""

from dataclasses import dataclass
import math
import time


MISSING_EVIDENCE_REASONS = frozenset({"no_evidence", "low_coverage", "too_few_frames"})


@dataclass
class AttributionSnapshot:
    rows: list
    rejected: list
    diagnostics: list | None = None
    missing_row_face_observed: bool = False


def has_observed_face_candidates(rows, presence, tolerance=.09):
    """Permit a wait only for actual historical face observations near a gap.

    This is not an attribution rule or a coverage estimate.  In particular,
    a small/unscored-face sentinel (-1), a face at the current display time, or
    a face observed only for a different already-supported row cannot open the
    retry gate.  The boundary tolerance matches visible_candidates in live.py.
    """
    for row in rows:
        decision = row["decision"]
        if decision.speaker_id is not None or decision.reason not in MISSING_EVIDENCE_REASONS:
            continue
        start, end = row["start"] - tolerance, row["end"] + tolerance
        if any(start <= t <= end and any(tid >= 0 for tid in ids) for t, ids in presence):
            return True
    return False


@dataclass(frozen=True)
class EvidenceWaitResult:
    snapshot: AttributionSnapshot
    initial_reasons: tuple
    final_reasons: tuple
    initial_missing_row_face_observed: bool
    final_missing_row_face_observed: bool
    retry_count: int
    watermark_wait_seconds: float
    evidence_wait_seconds: float
    evaluation_seconds: float
    elapsed_seconds: float
    budget_seconds: float
    stop_reason: str
    wait_causes: tuple

    @property
    def wait_seconds(self):
        return self.watermark_wait_seconds + self.evidence_wait_seconds

    def diagnostic_data(self):
        """JSON-safe metadata; elapsed includes evaluation, wait does not.

        Candidate flags refer only to remaining missing-evidence rows.  A final
        false flag after matching means those missing rows are gone, not that
        faces disappeared from the camera.
        """
        return {
            "initial_reasons": list(self.initial_reasons),
            "final_reasons": list(self.final_reasons),
            "initial_missing_row_face_observed": self.initial_missing_row_face_observed,
            "final_missing_row_face_observed": self.final_missing_row_face_observed,
            "retry_count": self.retry_count,
            "wait_causes": list(self.wait_causes),
            "stop_reason": self.stop_reason,
            "budget_ms": round(self.budget_seconds * 1000),
            "watermark_wait_ms": round(self.watermark_wait_seconds * 1000),
            "evidence_wait_ms": round(self.evidence_wait_seconds * 1000),
            "evaluation_ms": round(self.evaluation_seconds * 1000),
            "elapsed_ms": round(self.elapsed_seconds * 1000),
        }


def wait_for_attribution(evaluate, *, watermark, voice_end, wait_seconds,
                         stop_event, clock=None, poll_seconds=.02):
    """Retry attribution for observed-face gaps within the same ASD wait deadline.

    ``evaluate`` returns an AttributionSnapshot using the caller's normal
    attribution rules.  It must acquire/release the application lock itself; no
    lock may remain held when this helper calls stop_event.wait().  Identity
    resolution and publishing belong to the caller, after the final snapshot.
    The callback re-evaluates its whole result; missing-row reasons only control
    whether another wait is allowed.  An actual face must have been observed near
    at least one such row, rather than being assumed from a current person ID.

    The deadline starts before the existing processing-watermark wait.  Initial
    evaluation and retry computation consume the remaining deadline too.  A wait
    is capped to that remaining time; one final, non-sleeping evaluation is allowed
    when that wait returns at the deadline, just as the initial evaluation follows
    the original watermark wait.  No extra wait budget is started.  Scheduler and
    evaluation time are reported separately rather than claimed to be hard-real-
    time bounds.
    """
    wait_seconds = float(wait_seconds)
    poll_seconds = float(poll_seconds)
    if not math.isfinite(wait_seconds) or wait_seconds < 0:
        raise ValueError("ASD wait budget must be finite and nonnegative.")
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Evidence poll interval must be finite and positive.")
    if not math.isfinite(float(voice_end)):
        raise ValueError("Speech end timestamp must be finite.")
    clock = time.perf_counter if clock is None else clock
    started = clock()
    deadline = started + wait_seconds
    watermark_wait = 0.0
    evidence_wait = 0.0
    evaluation_seconds = 0.0
    retry_count = 0
    causes = []

    while not stop_event.is_set() and watermark() < voice_end:
        remaining = deadline - clock()
        if remaining <= 0:
            break
        if "watermark" not in causes:
            causes.append("watermark")
        before = clock()
        stop_event.wait(min(poll_seconds, remaining))
        watermark_wait += max(0.0, clock() - before)

    def evaluate_timed():
        nonlocal evaluation_seconds
        before = clock()
        snapshot = evaluate()
        evaluation_seconds += max(0.0, clock() - before)
        return snapshot

    snapshot = evaluate_timed()
    initial_reasons = tuple(str(row["decision"].reason) for row in snapshot.rows)
    initial_candidates = bool(snapshot.missing_row_face_observed)
    while True:
        if not snapshot.rows:
            stop_reason = "no_output_rows"
            break
        if not any(row["decision"].speaker_id is None
                   and row["decision"].reason in MISSING_EVIDENCE_REASONS
                   for row in snapshot.rows):
            stop_reason = "no_missing_evidence_rows"
            break
        if not snapshot.missing_row_face_observed:
            stop_reason = "no_observed_face_candidates"
            break
        if stop_event.is_set():
            stop_reason = "cancelled"
            break
        remaining = deadline - clock()
        if remaining <= 0:
            stop_reason = "budget_exhausted"
            break
        if "missing_evidence" not in causes:
            causes.append("missing_evidence")
        before = clock()
        stop_event.wait(min(poll_seconds, remaining))
        evidence_wait += max(0.0, clock() - before)
        if stop_event.is_set():
            stop_reason = "cancelled"
            break
        snapshot = evaluate_timed()
        retry_count += 1

    return EvidenceWaitResult(
        snapshot=snapshot, initial_reasons=initial_reasons,
        final_reasons=tuple(str(row["decision"].reason) for row in snapshot.rows),
        initial_missing_row_face_observed=initial_candidates,
        final_missing_row_face_observed=bool(snapshot.missing_row_face_observed),
        retry_count=retry_count, watermark_wait_seconds=watermark_wait,
        evidence_wait_seconds=evidence_wait, evaluation_seconds=evaluation_seconds,
        elapsed_seconds=max(0.0, clock() - started), budget_seconds=wait_seconds,
        stop_reason=stop_reason, wait_causes=tuple(causes),
    )
