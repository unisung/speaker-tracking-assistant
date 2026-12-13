"""Visible lip landmarks and timestamped aperture movement for ASD."""
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

LIP_POINTS = (61, 78, 13, 14, 308, 291)


def motion_scores_at(history, times):
    """Nearest reliable mouth observation, with no extrapolation across gaps."""
    if not history:
        return np.full(len(times), np.nan)
    observations = np.asarray(history, dtype=float)
    ts = observations[:, 0]
    right = np.clip(np.searchsorted(ts, times), 0, len(ts) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(abs(ts[left] - times) < abs(ts[right] - times), left, right)
    return np.where(abs(ts[nearest] - times) <= .09, observations[nearest, 1], np.nan)


def support_scores(scores, observations, times):
    """Use motion to strengthen close ASD evidence when all candidates are measured."""
    if len(scores) < 2:
        return scores
    ids = list(scores)
    logits = np.stack([scores[tid] for tid in ids])
    movement = np.stack([motion_scores_at(observations.get(tid), times) for tid in ids])
    all_measured = np.isfinite(movement).all(axis=0)
    supported = all_measured & ((movement >= .06).sum(axis=0) == 1)
    # Motion is a bounded supplement and cannot turn ASD-negative evidence positive.
    bonus = np.where(supported & (movement >= .06) & (logits > 0), .5, 0)
    return dict(zip(ids, logits + bonus))


class LipTracker:
    def __init__(self, model_path, max_faces):
        import mediapipe as mp

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"{path}: 먼저 python setup_lips.py를 실행하세요.")
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path.resolve())),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.apertures = defaultdict(deque)
        self.last_ms = -1
        self.fallback = None
        self.fallback_options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path.resolve())),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.last_rescue = {}
        self.overlay_cache = {}

    def close(self):
        self.detector.close()
        if self.fallback is not None:
            self.fallback.close()

    def update(self, rgb, tracked, timestamp):
        import cv2

        for tid, history in list(self.apertures.items()):
            while history and history[0][0] < timestamp - .38:
                history.popleft()
            if not history:
                del self.apertures[tid]
        if not tracked:
            self.overlay_cache.clear()
            return {}, {}
        height, width = rgb.shape[:2]
        image = rgb
        if width > 640:
            image = cv2.resize(rgb, (640, round(height * 640 / width)), interpolation=cv2.INTER_AREA)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        self.last_ms = max(self.last_ms + 1, int(timestamp * 1000))
        result = self.detector.detect_for_video(image, self.last_ms)
        matches = defaultdict(list)
        for face in result.face_landmarks:
            nose_x, nose_y = face[1].x * width, face[1].y * height
            candidates = [tid for tid, (x1, y1, x2, y2) in tracked.items()
                          if x1 <= nose_x <= x2 and y1 <= nose_y <= y2]
            if len(candidates) == 1:
                points = np.array([(face[i].x * width, face[i].y * height) for i in LIP_POINTS])
                matches[candidates[0]].append(points)
        self.last_rescue = {tid: t for tid, t in self.last_rescue.items() if tid in tracked}
        missing = [tid for tid in tracked if len(matches.get(tid, ())) != 1]
        missing.sort(key=lambda tid: self.last_rescue.get(tid, -np.inf))
        if missing:
            tid = missing[0]
            if timestamp - self.last_rescue.get(tid, -np.inf) >= .18:
                self.last_rescue[tid] = timestamp
                points = self._recover_face(rgb, tracked[tid])
                if points is not None:
                    matches[tid] = [points]

        observations = {}
        overlay = {}
        for tid in list(self.overlay_cache):
            if tid not in tracked or timestamp - self.overlay_cache[tid][0] > .25:
                del self.overlay_cache[tid]
        for tid, items in matches.items():
            if len(items) != 1:
                continue
            points = items[0]
            lip_width = np.linalg.norm(points[0] - points[-1])
            if lip_width < 8:
                continue
            opening = np.linalg.norm(points[2] - points[3]) / lip_width
            history = self.apertures[tid]
            history.append((timestamp, opening))
            motion = np.nan
            if len(history) >= 3 and timestamp - history[0][0] >= .14:
                values = [sample[1] for sample in history]
                motion = float(np.percentile(values, 85) - np.percentile(values, 15))
            observations[tid] = motion
            box = np.asarray(tracked[tid])
            relative = (points - box[:2]) / (box[2:] - box[:2])
            self.overlay_cache[tid] = (timestamp, relative)
            overlay[tid] = (points.round().astype(int), motion, False)

        for tid, (_, relative) in self.overlay_cache.items():
            if tid not in overlay:
                box = np.asarray(tracked[tid])
                points = box[:2] + relative * (box[2:] - box[:2])
                overlay[tid] = (points.round().astype(int), np.nan, True)
        return overlay, observations

    def _recover_face(self, rgb, box):
        import cv2

        height, width = rgb.shape[:2]
        x1, y1, x2, y2 = box
        pad = .18 * max(x2 - x1, y2 - y1)
        left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        right, bottom = min(width, int(x2 + pad)), min(height, int(y2 + pad))
        crop = rgb[top:bottom, left:right]
        if not crop.size:
            return None
        if self.fallback is None:
            self.fallback = self.mp.tasks.vision.FaceLandmarker.create_from_options(self.fallback_options)
        resized = cv2.resize(crop, (192, 192))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=resized)
        result = self.fallback.detect(image)
        if not result.face_landmarks:
            return None
        face = result.face_landmarks[0]
        nose = (left + face[1].x * (right - left), top + face[1].y * (bottom - top))
        if not (x1 <= nose[0] <= x2 and y1 <= nose[1] <= y2):
            return None
        return np.array([(left + face[i].x * (right - left),
                          top + face[i].y * (bottom - top)) for i in LIP_POINTS])


def sustained_lip_speaker(samples, start, end):
    """Identify sustained exclusive mouth motion with complete visible-face coverage."""
    if end - start < .32:
        return None, 0.0
    # Only measured frames count. Missing detections and display-only points add no votes.
    frames = [(t, visible, motion) for t, visible, motion in samples if start <= t <= end]
    if len(frames) < 4:
        return None, 0.0
    ids = frames[0][1]
    if not ids or -1 in ids or any(visible != ids for _, visible, _ in frames):
        return None, 0.0

    measured_sec = 0.0
    votes = defaultdict(float)
    for (t, _, motion), (next_t, _, _) in zip(frames, frames[1:]):
        duration = next_t - t
        if duration <= 0 or duration > .15:
            continue
        if any(tid not in motion or not np.isfinite(motion[tid]) for tid in ids):
            continue
        measured_sec += duration
        ranked = sorted(ids, key=motion.__getitem__, reverse=True)
        strongest = motion[ranked[0]]
        if len(ranked) == 1 and strongest >= .08:
            votes[ranked[0]] += duration
        elif len(ranked) > 1 and strongest >= .07 and motion[ranked[1]] <= .04:
            votes[ranked[0]] += duration

    min_coverage = .75 if len(ids) == 1 else .65
    if measured_sec < min_coverage * (end - start) or len(votes) != 1:
        return None, 0.0
    speaker, duration = next(iter(votes.items()))
    min_agreement = .80 if len(ids) == 1 else .75
    if duration >= .25 and duration >= min_agreement * measured_sec:
        return speaker, duration / (end - start)
    return None, 0.0
