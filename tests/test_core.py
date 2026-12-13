"""화자 배정, 발화 분할, 얼굴 추적, 인물 ID의 핵심 동작 확인."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speaker_app.core import BoxTracker, ScoreTimeline, VadSegmenter  # noqa: E402
from speaker_app.live import LiveConfig, choose_speaker  # noqa: E402


def timeline(scores, seconds=2.0):
    result = ScoreTimeline(25)
    times = np.arange(0, seconds, .04) + .02
    result.add(times, {tid: np.full(len(times), value) for tid, value in scores.items()})
    return result


def choose(scores):
    return choose_speaker(timeline(scores), LiveConfig(), (), .2, 1.4)


def test_clear_speaker_among_four_is_selected():
    decision = choose({1: -2.0, 2: 2.5, 3: -1.5, 4: -2.2})
    assert (decision.speaker_id, decision.reason) == (2, "matched")


def test_nobody_speaking_on_screen_stays_unknown():
    decision = choose({1: -2.0, 2: -1.5, 3: -1.8, 4: -2.2})
    assert (decision.speaker_id, decision.reason) == (None, "below_threshold")


def test_two_similar_scores_are_not_guessed():
    assert choose({1: 2.0, 2: 2.1}).speaker_id is None


def test_missing_evidence_stays_unknown():
    decision = choose_speaker(ScoreTimeline(25), LiveConfig(), (), 0, 1)
    assert (decision.speaker_id, decision.reason) == (None, "no_evidence")


def test_vad_splits_two_utterances_on_silence():
    segmenter = VadSegmenter(frame_ms=20, end_silence_sec=.36, max_utterance_sec=12)
    pattern = [True] * 50 + [False] * 40 + [True] * 50 + [False] * 40
    pcm, out = b"\0" * 640, []
    for i, speech in enumerate(pattern):
        out += segmenter.feed(i * .02, pcm, speech)
    out += segmenter.flush()
    assert len(out) == 2


def test_four_moving_faces_keep_their_ids():
    tracker = BoxTracker()
    boxes = [(i * 200, 100, i * 200 + 100, 220) for i in range(4)]
    first = tracker.update(boxes, 0.0)
    ids = {tid: box[0] for tid, box in first.items()}
    for step in range(1, 20):
        moved = [(x1 + step, y1, x2 + step, y2) for x1, y1, x2, y2 in reversed(boxes)]
        tracked = tracker.update(moved, step * .07)
    assert len(ids) == 4
    assert {tid: box[0] - 19 for tid, box in tracked.items()} == ids
