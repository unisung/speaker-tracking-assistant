"""Download the exact official OpenCV YuNet/SFace weights, or check them offline.

No package installation, OpenCV import, or camera/network access during --check.
Existing files are never overwritten. A download is committed only after byte
count and SHA-256 verification; partial downloads are removed on failure.

Official verification sources (checked 2026-12-07):
https://github.com/opencv/opencv_zoo/commit/47534e27c9851bb1128ccc0102f1145e27f23f98
https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
https://huggingface.co/opencv/face_recognition_sface/raw/main/face_recognition_sface_2021dec.onnx
The last two are Git LFS pointers: oid sha256 is the digest of the actual ONNX,
not the digest of the pointer text. Downloads below pin the Zoo commit as well.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen


ZOO_COMMIT = "47534e27c9851bb1128ccc0102f1145e27f23f98"
BASE_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_COMMIT}/models"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "vendor" / "face_reid"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    relative_path: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.relative_path}"


MODELS = (
    ModelSpec(
        "face_detection_yunet_2023mar.onnx",
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        232589,
    ),
    ModelSpec(
        "face_recognition_sface_2021dec.onnx",
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        38696353,
    ),
)


def check_model(path: Path, spec: ModelSpec) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing file" if not path.exists() else "not a regular file"
    try:
        size = path.stat().st_size
        if size != spec.size:
            return False, f"wrong size: {size} bytes; expected {spec.size} (possibly a Git LFS pointer or incomplete download)"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != spec.sha256:
            return False, f"SHA-256 mismatch: {digest.hexdigest()}"
        return True, f"verified {spec.size} bytes; SHA-256 {spec.sha256}"
    except OSError as exc:
        return False, f"cannot read file: {exc}"


def download_model(directory: Path, spec: ModelSpec, timeout: float = 45.0) -> Path:
    directory = Path(directory)
    target = directory / spec.filename
    if target.exists() or target.is_symlink():
        valid, reason = check_model(target, spec)
        if valid:
            return target
        raise RuntimeError(
            f"Existing file preserved: {target}: {reason}. "
            "Move that file aside before retrying; this script will not overwrite it."
        )
    directory.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        request = Request(spec.url, headers={"User-Agent": "speaker-app-reid-setup/1.0", "Accept": "application/octet-stream"})
        with urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{spec.filename}.", suffix=".part", dir=directory, delete=False) as output:
                temp_path = Path(output.name)
                digest, total = hashlib.sha256(), 0
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > spec.size:
                        raise RuntimeError(f"Download larger than expected for {spec.filename}; no file installed")
                    digest.update(block)
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
        if total != spec.size or digest.hexdigest() != spec.sha256:
            raise RuntimeError(
                f"Verification failed for {spec.filename}: got {total} bytes, "
                f"SHA-256 {digest.hexdigest()}; expected {spec.size} bytes, {spec.sha256}. "
                "No file installed. A Git LFS pointer/HTML response is not a model."
            )
        # Both files are on the same filesystem. Creating a hard link publishes
        # the complete verified file atomically and fails if target exists, even
        # when another process created it while this download was running.
        # No os.replace fallback: that could overwrite the other process's file.
        try:
            os.link(temp_path, target)
        except FileExistsError:
            valid, reason = check_model(target, spec)
            if not valid:
                raise RuntimeError(f"Another file appeared at {target}; it was preserved: {reason}")
        except OSError as exc:
            raise RuntimeError(
                f"Cannot atomically install {target} without overwriting: {exc}. "
                "Use a local filesystem supporting hard links (for example NTFS)."
            ) from exc
        return target
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Install/check pinned OpenCV YuNet and SFace ONNX models for local face ReID.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Model directory; default: vendor/face_reid beside this script")
    parser.add_argument("--check", action="store_true", help="Only check local byte counts and SHA-256; do not download or modify files")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-network-operation timeout in seconds (download mode only)")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 300:
        parser.error("--timeout must be greater than zero and at most 300 seconds")
    directory = args.model_dir.expanduser().resolve()
    failed = False
    for spec in MODELS:
        target = directory / spec.filename
        if not args.check:
            try:
                download_model(directory, spec, timeout=args.timeout)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"[ERROR] {spec.filename}: {exc}", file=sys.stderr)
                failed = True
                continue
        valid, reason = check_model(target, spec)
        print(f"[{'OK' if valid else 'FAIL'}] {spec.filename}: {reason}")
        failed |= not valid
    if not failed:
        print(f"Model files ready: {directory}")
        print("This verifies model bytes only. Camera quality, OpenCV inference, and re-entry accuracy still require a local test.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
