"""Optional CPU face embeddings for reconnecting short-lived face tracks.

YuNet supplies five landmarks; SFace aligns the original BGR image and embeds
that crop. This module does not assign a person ID, identify a named person, or
decide who is speaking. Instantiate and call it on one dedicated worker thread;
OpenCV DNN instances are not shared with the capture/ASD/STT threads.

Quality and association cutoffs below are conservative starting heuristics, not
measured accuracy guarantees. Missing or ambiguous evidence yields no embedding.
"""

from __future__ import annotations

import importlib
import math
import operator
from pathlib import Path
from typing import Mapping

import numpy as np


YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    overlap = float(intersection[0] * intersection[1])
    a_size, b_size = a[2:] - a[:2], b[2:] - b[:2]
    union = float(a_size[0] * a_size[1] + b_size[0] * b_size[1] - overlap)
    return overlap / union if union > 0.0 else 0.0


def _safe_box(value, width: int, height: int, min_visible: float = 0.75):
    """Accept xyxy coordinates without silently reversing or expanding a box."""
    try:
        box = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    if box.size != 4 or not np.isfinite(box).all():
        return None
    # Reject absurd coordinates before subtracting/multiplying, avoiding float
    # overflow as well as a giant malformed box matching an unrelated face.
    if np.max(np.abs(box)) > 4.0 * max(width, height):
        return None
    size = box[2:] - box[:2]
    if np.any(size <= 0.0):
        return None
    clipped = np.clip(box, [0.0, 0.0, 0.0, 0.0], [width, height, width, height])
    clipped_size = clipped[2:] - clipped[:2]
    if np.any(clipped_size <= 0.0):
        return None
    visible = float(np.prod(clipped_size) / np.prod(size))
    return clipped if visible >= min_visible else None


def _create_api(cv, class_name: str, legacy_name: str):
    factory = getattr(getattr(cv, class_name, None), "create", None)
    if not callable(factory):
        factory = getattr(cv, legacy_name, None)
    if not callable(factory):
        version = getattr(cv, "__version__", "unknown")
        raise RuntimeError(
            f"OpenCV {version} has no {class_name}.create API. "
            "Use an OpenCV build supporting YuNet FaceDetectorYN and SFace "
            "FaceRecognizerSF in this virtual environment. "
            "The application does not install or replace OpenCV automatically."
        )
    return factory


class SFaceEncoder:
    """Encode unambiguous, usable faces keyed by the caller's transient track ID.

    ``boxes_by_track_id`` contains xyxy boxes from the *same frame*. Do not pass
    predicted/stale boxes or mix a current frame with an earlier track snapshot.
    The caller must discard results if that track generation is no longer valid.

    ``encode`` returns independent, normalized float32 arrays of shape ``(128,)``.
    Unsupported image shape/dtype is a caller error. An unavailable model/backend
    raises a clear exception; per-face quality/alignment failures are omitted.
    """

    def __init__(
        self,
        model_dir,
        *,
        min_face_size: int = 48,
        min_eye_distance: float = 12.0,
        min_sharpness: float = 35.0,
        min_contrast: float = 12.0,
        min_detection_score: float = 0.9,
        min_match_iou: float = 0.45,
        match_margin: float = 0.12,
        max_detection_side: int = 960,
    ):
        parameters = (
            min_face_size, min_eye_distance, min_sharpness, min_contrast,
            min_detection_score, min_match_iou, match_margin, max_detection_side,
        )
        if not all(math.isfinite(float(v)) for v in parameters):
            raise ValueError("ReID quality parameters must be finite")
        if min_face_size < 16 or min_eye_distance <= 0 or max_detection_side < 128:
            raise ValueError("Invalid ReID face/detector dimensions")
        if min_sharpness < 0 or min_contrast < 0:
            raise ValueError("ReID sharpness and contrast cutoffs cannot be negative")
        if not (0 < min_detection_score <= 1 and 0 < min_match_iou <= 1 and 0 <= match_margin <= 1):
            raise ValueError("Invalid ReID confidence/association cutoff")
        self.min_face_size = int(min_face_size)
        self.min_eye_distance = float(min_eye_distance)
        self.min_sharpness = float(min_sharpness)
        self.min_contrast = float(min_contrast)
        self.min_detection_score = float(min_detection_score)
        self.min_match_iou = float(min_match_iou)
        self.match_margin = float(match_margin)
        self.max_detection_side = int(max_detection_side)

        directory = Path(model_dir).expanduser()
        paths = [directory / YUNET_FILENAME, directory / SFACE_FILENAME]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(
                    f"ReID model is missing: {path}. "
                    "Run setup_reid_models.py --model-dir with this directory, "
                    "then setup_reid_models.py --check."
                )
            if path.stat().st_size < 1024:
                raise RuntimeError(
                    f"ReID model is empty, incomplete, or a Git LFS pointer: {path}. "
                    "Run setup_reid_models.py --check --model-dir with this directory."
                )
        try:
            self._cv = importlib.import_module("cv2")
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "OpenCV (cv2) could not be imported for face ReID. "
                "Check the existing OpenCV installation in the active Python environment."
            ) from exc
        cv = self._cv
        detector_factory = _create_api(cv, "FaceDetectorYN", "FaceDetectorYN_create")
        recognizer_factory = _create_api(cv, "FaceRecognizerSF", "FaceRecognizerSF_create")
        try:
            backend, target = cv.dnn.DNN_BACKEND_OPENCV, cv.dnn.DNN_TARGET_CPU
            self._detector = detector_factory(
                str(paths[0]), "", (320, 320), self.min_detection_score,
                0.3, 5000, backend, target,
            )
            self._recognizer = recognizer_factory(str(paths[1]), "", backend, target)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load YuNet/SFace with OpenCV {getattr(cv, '__version__', 'unknown')} "
                f"on CPU: {exc}. Check model integrity with setup_reid_models.py --check "
                "and verify that this OpenCV build supports the 2023mar YuNet model."
            ) from exc
        if self._detector is None or self._recognizer is None:
            raise RuntimeError("OpenCV returned an empty YuNet or SFace model")

    def _landmarks_usable(self, row: np.ndarray, box: np.ndarray, width: int, height: int) -> bool:
        points = row[4:14].reshape(5, 2)
        if np.any(points < 0.0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
            return False
        size = box[2:] - box[:2]
        # Landmarks far outside their own face rectangle are not used to enroll
        # an identity even when the detector's confidence is high.
        if np.any(points < box[:2] - 0.1 * size) or np.any(points > box[2:] + 0.1 * size):
            return False
        eye_vector = points[1] - points[0]
        eye_distance = float(np.linalg.norm(eye_vector))
        if eye_distance < max(self.min_eye_distance, 0.15 * size[0]) or eye_distance > 0.8 * size[0]:
            return False
        # Reject extreme roll/profile/degenerate landmark arrangements. A later
        # frontal frame can supply evidence without poisoning the identity bank.
        if abs(float(eye_vector[1])) > 0.65 * eye_distance:
            return False
        eyes_mid = (points[0] + points[1]) * 0.5
        mouth_mid = (points[3] + points[4]) * 0.5
        face_axis = mouth_mid - eyes_mid
        face_height = float(np.linalg.norm(face_axis))
        if not (0.15 * size[1] <= face_height <= 0.75 * size[1]) or face_axis[1] <= 0:
            return False
        mouth_width = float(np.linalg.norm(points[4] - points[3]))
        if not (0.08 * size[0] <= mouth_width <= 0.65 * size[0]):
            return False
        nose_across_eyes = float(np.dot(points[2] - points[0], eye_vector) / (eye_distance ** 2))
        nose_down_face = float(np.dot(points[2] - eyes_mid, face_axis) / (face_height ** 2))
        return 0.1 <= nose_across_eyes <= 0.9 and 0.05 <= nose_down_face <= 1.1

    def _quality_usable(self, frame: np.ndarray, box: np.ndarray) -> bool:
        x1, y1 = np.floor(box[:2]).astype(int)
        x2, y2 = np.ceil(box[2:]).astype(int)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        gray = self._cv.cvtColor(crop, self._cv.COLOR_BGR2GRAY)
        if float(np.std(gray)) < self.min_contrast:
            return False
        sharpness = float(self._cv.Laplacian(gray, self._cv.CV_64F).var())
        return math.isfinite(sharpness) and sharpness >= self.min_sharpness

    def encode(self, frame_bgr: np.ndarray, boxes_by_track_id: Mapping[int, np.ndarray]) -> dict[int, np.ndarray]:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8:
            raise ValueError("SFaceEncoder expects a uint8 BGR image")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or min(frame_bgr.shape[:2]) < 1:
            raise ValueError("SFaceEncoder expects a non-empty H x W x 3 BGR image")
        height, width = frame_bgr.shape[:2]
        tracks = {}
        for track_id, raw_box in boxes_by_track_id.items():
            try:
                if isinstance(track_id, (bool, np.bool_)):
                    continue
                tid = operator.index(track_id)
            except TypeError:
                continue
            box = _safe_box(raw_box, width, height)
            if box is not None and np.min(box[2:] - box[:2]) >= self.min_face_size:
                tracks[tid] = box
        if not tracks:
            return {}

        # A single detector pass gives one global set of face rows. Per-track
        # independent crops can return the same neighbor twice and contaminate
        # two identity templates; global matching explicitly prevents that.
        all_boxes = np.stack(list(tracks.values()))
        sizes = all_boxes[:, 2:] - all_boxes[:, :2]
        low = np.floor(np.min(all_boxes[:, :2] - 0.25 * sizes, axis=0)).astype(int)
        high = np.ceil(np.max(all_boxes[:, 2:] + 0.25 * sizes, axis=0)).astype(int)
        x0, y0 = np.maximum(low, 0)
        x1, y1 = np.minimum(high, [width, height])
        roi = np.ascontiguousarray(frame_bgr[y0:y1, x0:x1])
        roi_h, roi_w = roi.shape[:2]
        scale = min(1.0, self.max_detection_side / max(roi_h, roi_w))
        if scale < 1.0:
            target_size = (max(1, int(round(roi_w * scale))), max(1, int(round(roi_h * scale))))
            image = self._cv.resize(roi, target_size, interpolation=self._cv.INTER_AREA)
        else:
            image = roi
        scale_x, scale_y = image.shape[1] / roi_w, image.shape[0] / roi_h
        try:
            self._detector.setInputSize((image.shape[1], image.shape[0]))
            _, detected = self._detector.detect(image)
        except Exception as exc:
            raise RuntimeError(f"YuNet ReID landmark inference failed: {exc}") from exc
        if detected is None:
            return {}
        try:
            rows = np.asarray(detected, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return {}
        if rows.ndim != 2 or rows.shape[1] != 15:
            return {}

        candidates = []
        for detection in rows:
            if not np.isfinite(detection).all() or not self.min_detection_score <= detection[14] <= 1.0:
                continue
            row = detection.copy()
            # Convert xywh + five xy landmarks back to original-frame pixels.
            row[0], row[1] = row[0] / scale_x + x0, row[1] / scale_y + y0
            row[2], row[3] = row[2] / scale_x, row[3] / scale_y
            row[4:14:2] = row[4:14:2] / scale_x + x0
            row[5:14:2] = row[5:14:2] / scale_y + y0
            box = _safe_box([row[0], row[1], row[0] + row[2], row[1] + row[3]], width, height, 0.90)
            if box is None or np.min(box[2:] - box[:2]) < self.min_face_size:
                continue
            if not self._landmarks_usable(row, box, width, height):
                continue
            if not self._quality_usable(frame_bgr, box):
                continue
            candidates.append((row, box))
        # Defense in depth if a backend returns duplicate detector rows despite
        # YuNet NMS. One physical detection cannot be consumed twice.
        unique = []
        for row, box in sorted(candidates, key=lambda item: -float(item[0][14])):
            if not any(_iou(box, other_box) >= 0.65 for _, other_box in unique):
                unique.append((row, box))
        if not unique:
            return {}

        ids = list(tracks)
        overlaps = np.array([[_iou(tracks[tid], box) for _, box in unique] for tid in ids])
        output = {}
        for ti, tid in enumerate(ids):
            di = int(np.argmax(overlaps[ti]))
            score = float(overlaps[ti, di])
            if score < self.min_match_iou or int(np.argmax(overlaps[:, di])) != ti:
                continue
            competitors = np.delete(overlaps[ti], di)
            other_tracks = np.delete(overlaps[:, di], ti)
            if competitors.size and score - float(np.max(competitors)) < self.match_margin:
                continue
            if other_tracks.size and score - float(np.max(other_tracks)) < self.match_margin:
                continue
            row, _ = unique[di]
            try:
                aligned = self._recognizer.alignCrop(frame_bgr, row.astype(np.float32))
            except self._cv.error:
                continue
            if aligned is None or np.asarray(aligned).size == 0:
                continue
            try:
                raw_feature = self._recognizer.feature(aligned)
            except Exception as exc:
                raise RuntimeError(f"SFace ReID embedding inference failed: {exc}") from exc
            try:
                feature = np.array(raw_feature, dtype=np.float32, copy=True).reshape(-1)
            except (TypeError, ValueError, OverflowError):
                continue
            if feature.size != 128 or not np.isfinite(feature).all():
                continue
            norm = float(np.linalg.norm(feature.astype(np.float64)))
            if not math.isfinite(norm) or norm <= 1e-12:
                continue
            output[tid] = (feature.astype(np.float64) / norm).astype(np.float32, copy=True)
        return output
