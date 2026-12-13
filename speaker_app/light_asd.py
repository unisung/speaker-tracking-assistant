"""Portable inference adapter for the official Junhua-Liao/Light-ASD checkout.

Upstream contracts checked against:
https://github.com/Junhua-Liao/Light-ASD/blob/main/ASD.py
https://github.com/Junhua-Liao/Light-ASD/blob/main/model/Model.py
https://github.com/Junhua-Liao/Light-ASD/blob/main/model/faceDetector/s3fd/__init__.py
https://github.com/Junhua-Liao/Light-ASD/blob/main/model/faceDetector/s3fd/box_utils.py
https://github.com/Junhua-Liao/Light-ASD/blob/main/Columbia_test.py

No model downloads or repository source edits. Call the loader before starting
threads: the upstream S3FD import uses a path relative to process-wide CWD.
"""

from contextlib import contextmanager
from pathlib import Path
import importlib
import os
import sys


@contextmanager
def _asd_temporary_cwd(path):
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


def _asd_within(path, root):
    try:
        Path(path).resolve().relative_to(root)
        return True
    except (ValueError, TypeError):
        return False


def _asd_check_imports(root):
    names = ("model", "model.Model", "model.Encoder", "model.Classifier",
             "model.faceDetector", "model.faceDetector.s3fd",
             "model.faceDetector.s3fd.nets", "model.faceDetector.s3fd.box_utils",
             "loss")
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        origin = getattr(module, "__file__", None)
        locations = [origin] if origin else list(getattr(module, "__path__", ()))
        if not locations or not all(_asd_within(p, root) for p in locations):
            raise RuntimeError(
                f"Module name collision: {name!r} is already loaded from "
                f"{locations}. Restart the kernel and load Light-ASD first."
            )


def _asd_nms_numpy(detections, threshold):
    """Preserve S3FD's overlap formula without the removed np.int alias."""
    import numpy as np
    if len(detections) == 0:
        return np.empty(0, dtype=np.int64)
    boxes = np.asarray(detections, dtype=np.float64)
    left, top, right, bottom = boxes[:, :4].T
    # Upstream uses continuous coordinates for both area and intersection.
    areas = (right - left) * (bottom - top)
    order = boxes[:, 4].argsort()[::-1]
    keep = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        width = np.maximum(0.0, np.minimum(right[current], right[rest])
                           - np.maximum(left[current], left[rest]))
        height = np.maximum(0.0, np.minimum(bottom[current], bottom[rest])
                            - np.maximum(top[current], top[rest]))
        intersection = width * height
        union = areas[current] + areas[rest] - intersection
        with np.errstate(divide="ignore", invalid="ignore"):
            overlaps = intersection / union
        order = rest[overlaps <= threshold]
    return np.asarray(keep, dtype=np.int64)


def load_light_asd(asd_dir, checkpoint_path, device, *, detector_only=False):
    """Return (S3FD detector, inference ASD wrapper) using strict tensor loads.

    checkpoint_path may be absolute or relative to asd_dir. The official TalkSet
    checkpoint has model.*, lossAV.FC.*, lossV.FC.* keys and CUDA-tagged storages.
    CPU map_location avoids allocating on the checkpoint's original GPU.
    """
    root = Path(asd_dir).expanduser().resolve()
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    checkpoint = checkpoint.resolve()
    face_weight = root / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
    required = [face_weight]
    if not detector_only:
        required.extend((root / "model" / "Model.py", root / "loss.py", checkpoint))
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required Light-ASD file is missing/empty: {path}")
    _asd_check_imports(root)

    import torch
    from torch import nn

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    root_string = str(root)
    if root_string in sys.path:
        sys.path.remove(root_string)
    sys.path.insert(0, root_string)

    def read_weights(path):
        # No weights_only=False fallback: upstream files are tensor state_dicts.
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
            raise ValueError(f"Expected a tensor state_dict in {path}")
        cleaned = {}
        for key, value in state.items():
            new_key = key[7:] if key.startswith("module.") else key
            if new_key in cleaned:
                raise ValueError(f"Duplicate checkpoint key after prefix removal: {new_key}")
            cleaned[new_key] = value
        return cleaned

    with _asd_temporary_cwd(root):
        face_module = importlib.import_module("model.faceDetector.s3fd")
        _asd_check_imports(root)

        class SafeS3FD(face_module.S3FD):
            def __init__(self):
                # Keep upstream detect_faces, but replace its constructor so
                # BOTH model files use explicit weights_only=True.
                self.device = str(target)
                self.net = face_module.S3FDNet(device=self.device)
                self.net.load_state_dict(read_weights(face_weight), strict=True)
                self.net.to(target).eval()

        # Update only this imported adapter symbol; no global NumPy aliases and
        # no source modifications. Upstream detect_faces resolves this name.
        face_module.nms_ = _asd_nms_numpy
        detector = SafeS3FD()
        if detector_only:
            return detector, None
        model_module = importlib.import_module("model.Model")
        loss_module = importlib.import_module("loss")
        class InferenceASD(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model_module.ASD_Model()
                self.lossAV = loss_module.lossAV()
                self.lossV = loss_module.lossV()

        wrapper = InferenceASD()
        wrapper.load_state_dict(read_weights(checkpoint), strict=True)
        wrapper.to(target).eval()
    return detector, wrapper


def standard_crop(frame_bgr, box):
    """Return 112x112 uint8 crop using upstream cropScale=.40 geometry.

    Matches crop_video -> 224 resize -> grayscale -> central [56:168] region.
    Temporal median smoothing from the offline demo is deliberately external.
    Invalid boxes raise ValueError, so the caller can skip that observation.
    """
    import numpy as np
    import cv2

    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError("standard_crop requires an HxWx3 uint8 BGR frame.")
    x1, y1, x2, y2 = map(float, box[:4])
    height, width = frame_bgr.shape[:2]
    if (not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1):
        raise ValueError("Invalid face bbox coordinates.")
    half = max(x2 - x1, y2 - y1) / 2.0
    if half < 1.0 or half > max(height, width):
        raise ValueError("Face bbox size is outside supported image bounds.")
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        raise ValueError("Face bbox does not intersect the image.")
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    padding = int(half * 1.8)
    # Compute integer coordinates exactly as the padded upstream crop. Build
    # only the small crop canvas rather than padding the entire full-size frame.
    left = int(center_x + padding - half * 1.4) - padding
    right = int(center_x + padding + half * 1.4) - padding
    top = int(center_y + padding - half) - padding
    bottom = int(center_y + padding + half * 1.8) - padding
    crop = np.full((bottom - top, right - left, 3), 110, dtype=np.uint8)
    sx1, sy1 = max(0, left), max(0, top)
    sx2, sy2 = min(width, right), min(height, bottom)
    if sx2 > sx1 and sy2 > sy1:
        crop[sy1 - top:sy2 - top, sx1 - left:sx2 - left] = frame_bgr[sy1:sy2, sx1:sx2]
    square = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return gray[56:168, 56:168].copy()
