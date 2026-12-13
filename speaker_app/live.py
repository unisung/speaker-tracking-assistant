"""Webcam capture, concurrent inference and live captions."""
import csv
import json
import os
import queue
import sys
import threading
import time
import traceback
import wave
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly

from .core import BoxTracker, Decision, ScoreTimeline, TimedAudioBuffer, VadSegmenter
from .asd_models import load_asd
from .light_asd import standard_crop
from .lip_tracking import LipTracker, support_scores, sustained_lip_speaker
from .identity import PersonRegistry
from .identity_display import identity_for_row, identity_label, bubble_matches
from .attribution import attribute_phrase
from .caption_diagnostics import BubbleVisibilityMonitor
from .caption_lifetime import start_visible_bubble_lifetimes
from .evidence_wait import AttributionSnapshot, has_observed_face_candidates, wait_for_attribution


BUILD_ID = "speaker_audio_clock_v6"


@dataclass
class LiveConfig:
    # 아래 네 항목부터 확인하세요. 카메라 번호와 오디오 장치 번호는 별개입니다.
    lip_tracking: bool = False
    lip_fallback: bool = False
    asd_model: str = "light-asd"
    talknet_checkpoint: str = "vendor/talknet_backend/pretrain_TalkSet.model"
    asd_dir: str = "vendor/Light-ASD"
    asd_checkpoint: str = "weight/finetuning_TalkSet.model"
    video_device: int = 0
    audio_device: object = None  # list_audio_devices()에서 캡처보드/웹캠의 입력 번호 선택
    audio_channels: object = None  # None: 장치의 1~2채널을 열고 audio_channel 하나 선택
    audio_channel: int = 0       # 0: 왼쪽/첫 채널, 1: 오른쪽. 무조건 평균내지 않음
    audio_sample_rate: object = None  # None: 장치 기본값. 48k/44.1k도 16k로 변환
    # 양수: 오디오 타임스탬프를 나중으로 이동. 영상이 소리보다 150ms 늦으면 +0.15부터 시험.
    audio_video_offset_sec: float = 0.0
    device: str = "auto"         # auto / cuda / cpu (CPU 실시간 성능은 보장하지 않음)
    whisper_device: str = "auto" # GPU 경합 시 cpu 또는 두 번째 GPU(cuda:1) 선택 가능
    whisper_model: str = "small"
    language: str = "ko"
    initial_prompt: object = None  # 필요할 때 실제 전문용어만. 예상 대화문은 넣지 않음
    beam_size: int | None = 5
    asd_wait_sec: float = .8
    assume_single_speaker: bool = False
    video_width: int = 960
    video_height: int = 540
    detection_scales: tuple = (0.5, 0.8)
    face_confidence: float = 0.65
    min_face_px: int = 32
    max_faces: int = 4
    asd_window_sec: float = 1.0
    asd_interval_sec: float = 0.20
    asd_min_score: float = 0.0    # raw logit 기준. 확률이 아닙니다.
    asd_min_margin: float = 0.5
    asd_min_coverage: float = 0.60
    asd_min_agreement: float = 0.65
    max_crop_gap_sec: float = 0.18
    min_unique_crop_ratio: float = 0.33
    track_reentry_sec: float = 3.0
    # ReID features stay in memory for this run.  Zero retains the gallery until exit.
    reid: str = "auto"          # auto / on (required) / off (legacy tracking only)
    reid_dir: str = "vendor/face_reid"
    reid_threshold: float = 0.50  # starting values, not calibrated accuracy guarantees
    reid_margin: float = 0.08
    reid_retention_sec: float = 0.0
    reid_sample_sec: float = 0.35
    reid_max_result_age_sec: float = 3.0
    show_track_id: bool = False
    vad_mode: int = 1
    word_vad_context_sec: float = 0.0
    silence_sec: float = 0.60
    max_utterance_sec: float = 12.0
    vad_rms_floor_db: float = -60.0
    asr_min_logprob: float = -1.2
    asr_max_no_speech: float = 0.60
    max_asr_queue_age_sec: float = 30.0
    bubble_seconds: float = 6.0
    log_dir: str = "output"
    headless: bool = False
    save_utterance_audio: bool = False
    debug_attribution: bool = False
    font_path: str = "C:/Windows/Fonts/malgun.ttf"


def list_audio_devices():
    """번호/이름/입력 채널/기본 샘플레이트를 출력. 카메라 번호와 무관합니다."""
    import sounddevice as sd
    hostapis = sd.query_hostapis()
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            host = hostapis[d["hostapi"]]["name"]
            print(f"{i:3d} | {d['name']} | {host} | "
                  f"inputs={d['max_input_channels']} | {int(d['default_samplerate'])} Hz")
    print("웹캠 마이크 또는 USB 마이크의 번호를 선택하세요. 생략 시 OS 기본 입력을 사용합니다.")


def resolve_audio_settings(cfg, sd):
    try:
        d = sd.query_devices(cfg.audio_device, "input")
    except (ValueError, sd.PortAudioError) as exc:
        list_audio_devices()
        raise RuntimeError("마이크 번호를 목록에서 확인해 --audio-device로 지정하세요.") from exc
    channels = int(cfg.audio_channels or min(2, d["max_input_channels"]))
    if not 0 <= cfg.audio_channel < channels:
        raise ValueError("audio_channel은 열린 audio_channels 범위 안이어야 합니다.")
    rate = int(cfg.audio_sample_rate or d["default_samplerate"])
    if rate < 16000 or rate % 50:
        raise ValueError("20ms 단위 입력에 맞는 16000/32000/44100/48000/96000 Hz 등을 선택하세요.")
    sd.check_input_settings(device=cfg.audio_device, channels=channels,
                            samplerate=rate, dtype="float32")
    return d, channels, rate


def record_audio_check(cfg, seconds=5):
    """모델 실행 전에 선택한 입력을 듣기 위한 짧은 테스트. PCM 16-bit WAV 저장."""
    import sounddevice as sd
    d, channels, rate = resolve_audio_settings(cfg, sd)
    print(f"입력 확인: {d['name']} / {rate} Hz / 채널 {cfg.audio_channel}")
    raw = sd.rec(int(seconds * rate), samplerate=rate, channels=channels,
                 dtype="float32", device=cfg.audio_device, blocking=True)
    audio = raw[:, cfg.audio_channel]
    rms = 20 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-10))
    clipping = 100 * np.mean(np.abs(audio) >= .99)
    out = Path(cfg.log_dir).expanduser().resolve() / "selected_input_check.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"RMS={rms:.1f} dBFS / clipping={clipping:.2f}% / {out}")
    print("이 WAV에서 대화가 이미 작거나 깨지면 입력 장치·음량·마이크 위치부터 조정하세요.")
    return str(out)


class Audio20msConverter:
    """연속 샘플을 20ms/16kHz로 변환. 20ms 전후 문맥으로 블록 경계 필터 오차 방지.

    반환 (시작 시각, float32 샘플, 불연속 여부). 누락 구간은 합쳐 숨기지 않습니다.
    비16k 입력은 다음 20ms 블록을 기다려 중앙 구간만 resample합니다.
    """
    def __init__(self, input_rate):
        from math import gcd
        self.rate = int(input_rate)
        self.block = self.rate // 50
        g = gcd(self.rate, 16000)
        self.up, self.down = 16000 // g, self.rate // g
        self.buffer = np.empty(0, np.float32)
        self.start = None
        self.expected = None
        self.pending = None
        self.previous = None
        self.new_epoch = True

    def _render(self, right):
        t, middle, gap = self.pending
        left = self.previous if self.previous is not None else np.full_like(middle, middle[0])
        joined = np.concatenate([left, middle, right])
        y = resample_poly(joined, self.up, self.down)[320:640]
        if len(y) != 320:
            raise RuntimeError("오디오 resample 길이가 320이 아닙니다.")
        return t, y.astype(np.float32), gap

    def flush(self):
        result = []
        if self.pending is not None:
            result.append(self._render(np.full_like(self.pending[1], self.pending[1][-1])))
        self.pending = self.previous = None
        self.buffer = np.empty(0, np.float32)
        self.start = self.expected = None
        self.new_epoch = True
        return result

    def feed(self, t0, samples, discontinuity=False):
        samples = np.asarray(samples, np.float32).reshape(-1)
        result = []
        if self.expected is not None and (discontinuity or abs(t0 - self.expected) > .010):
            result.extend(self.flush())
        if self.expected is None:
            self.start = float(t0)
            self.expected = float(t0)
        # ADC→monotonic 변환의 작은 callback jitter는 샘플 개수 기반 시계로 제거.
        self.expected += len(samples) / self.rate
        self.buffer = np.concatenate([self.buffer, samples])
        while len(self.buffer) >= self.block:
            x = self.buffer[:self.block].copy()
            self.buffer = self.buffer[self.block:]
            t = self.start
            self.start += .020
            gap = self.new_epoch
            self.new_epoch = False
            if self.rate == 16000:
                result.append((t, x, gap))
            else:
                if self.pending is not None:
                    result.append(self._render(x))
                    self.previous = self.pending[1]
                self.pending = (t, x, gap)
        return result


def select_timed_crops(history, times, max_gap=.12, min_unique_ratio=.60, diagnostics=None):
    """실제 처리된 crop의 시각으로 25fps 격자 구성. 긴 정지/누락은 거부."""
    if not history:
        if diagnostics is not None:
            diagnostics.update(reason="no_crop_history", history_frames=0, unique_frames=0)
        return None
    ts = np.array([p[0] for p in history], dtype=np.float64)
    indices = np.searchsorted(ts, times)
    indices = np.clip(indices, 0, len(ts) - 1)
    previous = np.maximum(indices - 1, 0)
    use_prev = np.abs(ts[previous] - times) < np.abs(ts[indices] - times)
    indices[use_prev] = previous[use_prev]
    nearest_gap = float(np.max(np.abs(ts[indices] - times)))
    unique = np.unique(indices)
    observation_gap = float(np.max(np.diff(ts[unique]))) if len(unique) > 1 else 0.0
    minimum_unique = int(np.ceil(len(times) * min_unique_ratio))
    if diagnostics is not None:
        diagnostics.update(history_frames=len(history), target_frames=len(times),
                           unique_frames=len(unique), minimum_unique_frames=minimum_unique,
                           max_nearest_gap_sec=nearest_gap, max_observation_gap_sec=observation_gap)
    if nearest_gap > max_gap / 2:
        if diagnostics is not None:
            diagnostics["reason"] = "crop_time_gap"
        return None
    if len(unique) < minimum_unique:
        if diagnostics is not None:
            diagnostics["reason"] = "too_few_unique_crops"
        return None
    if observation_gap > max_gap:
        if diagnostics is not None:
            diagnostics["reason"] = "crop_observation_gap"
        return None
    if diagnostics is not None:
        diagnostics["reason"] = "ready"
    return np.stack([history[i][1] for i in indices]).astype(np.float32)


def visible_candidates(presence, times, tolerance=.09):
    """Find the visible IDs at each ASD timestamp."""
    if not presence:
        return [set() for _ in times]
    pts = np.asarray([p[0] for p in presence], dtype=np.float64)
    indices = np.clip(np.searchsorted(pts, times), 0, len(pts) - 1)
    prev = np.maximum(indices - 1, 0)
    use_prev = np.abs(pts[prev] - times) < np.abs(pts[indices] - times)
    indices[use_prev] = prev[use_prev]
    return [presence[i][1] if abs(pts[i] - t) <= tolerance else set()
            for i, t in zip(indices, times)]


def publish_asd_scores(timeline, times, scores, presence, publish_end, diagnostics=None):
    """Compare all visible faces and exclude scores from faces outside the frame."""
    times = np.asarray(times, dtype=np.float64)
    # Later overlapping windows may repair missing past bins. Already valid
    # evidence (including negative/non-speaking scores) remains immutable here.
    fresh = timeline.missing_mask(times) & (times < publish_end)
    visible = visible_candidates(presence, times)
    complete = np.array([bool(ids) and all(tid in scores and np.isfinite(scores[tid][i])
                                          for tid in ids)
                         for i, ids in enumerate(visible)], dtype=bool)
    accepted = fresh & complete
    masked_scores = {
        tid: np.where([tid in ids for ids in visible], values, np.nan)
        for tid, values in scores.items()
    }
    if accepted.any():
        timeline.add(times[accepted], {tid: values[accepted] for tid, values in masked_scores.items()})
    if diagnostics is not None:
        missing_ids = set()
        for index, ids in enumerate(visible):
            if fresh[index] and not complete[index]:
                missing_ids.update(tid for tid in ids if tid not in scores or not np.isfinite(scores[tid][index]))
        diagnostics.update(candidate_bin_attempts=int(fresh.sum()),
                           published_bins=int(accepted.sum()),
                           incomplete_bin_attempts=int((fresh & ~complete).sum()),
                           no_visible_candidate_bins=int(sum(fresh[i] and not ids for i, ids in enumerate(visible))),
                           missing_score_track_ids=sorted(missing_ids),
                           unscored_face_candidate=(-1 in missing_ids),
                           scored_track_ids=sorted(scores),
                           visible_track_ids=sorted(set().union(*visible) if visible else set()))
    return complete, int(np.sum(fresh & ~complete))


def finite_score_summary(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    return {"frames": len(values), "finite_frames": len(finite),
            "min": float(finite.min()) if len(finite) else None,
            "mean": float(finite.mean()) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
            "positive_frames": int((finite > 0).sum())}


class LiveMultiSpeaker:
    """수집, 얼굴검출, ASD, VAD, ASR을 독립 실행하는 단일 세션."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.stop_event = threading.Event()
        self.vision_done = threading.Event()
        self.audio_done = threading.Event()
        self.errors = queue.Queue()
        self.video_queue = queue.Queue(maxsize=1)
        self.audio_queue = queue.Queue(maxsize=200)
        self.utterance_queue = queue.Queue(maxsize=12)
        self.reid_queue = queue.Queue(maxsize=1)
        self.reid_results = queue.Queue(maxsize=2)
        self.identity_registry = None
        self.face_encoder = None
        self._last_reid_request = float("-inf")
        self.lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.audio_history = TimedAudioBuffer(16000, keep_seconds=45)
        self.score_history = ScoreTimeline(25, keep_seconds=120)
        self.face_history = defaultdict(deque)
        self.face_presence = deque()
        self.lip_history = deque()
        self.state = {"frame": None, "capture_time": 0.0, "tracked": {}, "lips": {}, "video_time": 0.0,
                      "scores": {}, "score_time": 0.0, "bubbles": {}, "identities": {},
                      "global_captions": deque(maxlen=6), "status": "Starting"}
        self.metrics = {"audio_overflow": 0, "audio_queue_drop": 0, "video_queue_drop": 0,
                        "audio_gap": 0, "asr_skipped": 0, "clock_fallback": 0,
                        "audio_callbacks": 0, "audio_clock_source": "not_started",
                        "clock_source_switches": 0, "clock_fallback_reanchors": 0,
                        "audio_adc_time": None, "audio_current_time": None,
                        "audio_callback_frames": 0, "audio_callback_age_ms": 0.0,
                        "rms_db": -100.0, "clipping_pct": 0.0, "vision_fps": 0.0,
                        "asd_runs": 0, "asd_skips": 0, "asd_faces": 0,
                        "incomplete_candidate_bins": 0,
                        "asd_published_bins": 0,
                        "asr_seconds": 0.0, "asr_rtf": 0.0, "small_faces": 0,
                        "reid_runs": 0, "reid_features": 0, "reid_seconds": 0.0,
                        "reid_job_replaced": 0, "reid_result_drop": 0}
        self.metrics.update(capture_fps=0.0, capture_gaps=0, detector_ms=0.0, vision_ms=0.0)
        self.threads = []
        self.session_start = time.perf_counter()
        self.session_wall = time.time()
        self.session_dir = Path(cfg.log_dir).expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.session_dir / "transcripts.csv"
        self.csv_fields = ["start_sec", "end_sec", "speaker", "text", "reason", "asd_score",
                           "margin", "coverage", "agreement", "asr_logprob", "latency_sec", "wav",
                           "track_id", "person_id", "identity_status"]
        with self.csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(self.csv_fields)
        self.audio_counter = 0
        self.callback_clock_offset = None
        # Missing host timestamps must not turn callback scheduling jitter into
        # sample loss. Advance this clock for every received buffer, including
        # buffers later dropped by our queue; pending_audio_gap preserves loss.
        self.callback_next_time = None
        self.last_callback_wall = None
        self.pending_audio_gap = False

    def _event(self, event, **values):
        row = {"event": event, "session_sec": round(time.perf_counter() - self.session_start, 3), **values}
        with self.log_lock:
            with (self.session_dir / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def _guard(self, name, fn):
        try:
            fn()
        except Exception:
            self.errors.put((name, traceback.format_exc()))
            self.stop_event.set()
        finally:
            if name == "vision":
                self.vision_done.set()
            if name == "audio":
                self.audio_done.set()

    def _start_thread(self, name, fn):
        thread = threading.Thread(target=self._guard, args=(name, fn), name=f"MultiSpeaker-{name}", daemon=True)
        self.threads.append(thread)
        thread.start()

    def _load_models(self):
        global cv2, torch, sd, webrtcvad, python_speech_features, Image, ImageDraw, ImageFont
        import cv2
        import torch
        import sounddevice as sd
        import webrtcvad
        import python_speech_features
        from PIL import Image, ImageDraw, ImageFont
        import whisper
        self._configure_reid()
        self.model_device = ("cuda" if torch.cuda.is_available() else "cpu") if self.cfg.device == "auto" else self.cfg.device
        self.stt_device = self.model_device if self.cfg.whisper_device == "auto" else self.cfg.whisper_device
        self.audio_info, self.audio_channels, self.input_rate = resolve_audio_settings(self.cfg, sd)
        audio_hostapi = sd.query_hostapis(self.audio_info["hostapi"])["name"]
        print(f"Audio: {self.audio_info['name']} / {self.input_rate} Hz / input channel {self.cfg.audio_channel}")
        print(f"Audio host API: {audio_hostapi}")
        print(f"{self.cfg.asd_model}: {self.model_device}; Whisper {self.cfg.whisper_model}: {self.stt_device}")
        self.detector, self.asd = load_asd(self.cfg, self.model_device)
        self.stt = whisper.load_model(self.cfg.whisper_model, device=self.stt_device,
                                      download_root=os.getenv("WHISPER_CACHE"))
        if not self.cfg.headless:
            self.font = ImageFont.truetype(self.cfg.font_path, 18)
        config_data = asdict(self.cfg)
        config_data.update({"audio_device_name": self.audio_info["name"], "actual_rate": self.input_rate,
                            "audio_hostapi": audio_hostapi, "audio_opened_channels": self.audio_channels,
                            "portaudio_version": sd.get_portaudio_version()[1],
                            "torch_version": torch.__version__, "opencv_version": cv2.__version__,
                            "python_version": sys.version, "session_wall_epoch": self.session_wall,
                            "reid_enabled": self.identity_registry is not None,
                            "resolved_asd_device": str(self.model_device),
                            "resolved_whisper_device": str(self.stt_device),
                            "asd_score_definition": "logit_speaking_minus_logit_not_speaking" if self.cfg.asd_model == "talknet" else "backend_raw_score",
                            "build": BUILD_ID,
                            "audio_clock_policy": "adc_when_valid_sample_count_when_missing",
                            "bubble_lifetime_policy": "first_eligible_render_within_publish_deadline",
                            "session_clock_state": "before_capture"})
        self.config_data = config_data
        self._write_config()

    def _write_config(self):
        config_data = dict(self.config_data)
        config_data["session_wall_epoch"] = self.session_wall
        (self.session_dir / "config.json").write_text(
            json.dumps(config_data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def _configure_reid(self):
        if self.cfg.reid not in {"auto", "on", "off"}:
            raise ValueError("reid must be auto, on or off")
        if self.cfg.reid == "off":
            print("ReID OFF: Person labels are temporary track IDs; re-entry is not preserved.")
            self._event("reid_disabled", mode="off", reason="requested")
            return
        if not np.isfinite(self.cfg.reid_max_result_age_sec) or self.cfg.reid_max_result_age_sec <= 0:
            raise ValueError("reid_max_result_age_sec must be finite and positive")
        from .face_reid import SFaceEncoder
        try:
            encoder = SFaceEncoder(self.cfg.reid_dir)
        except (RuntimeError, FileNotFoundError) as exc:
            if self.cfg.reid == "on":
                raise RuntimeError(f"ReID 초기화 실패: {exc}") from exc
            print(f"WARNING: ReID unavailable; tracking-only mode. {exc}")
            print("같은 Person ID의 재진입 복구가 필요하면 모델 설치 후 --reid on으로 실행하세요.")
            self._event("reid_disabled", mode="auto", reason=str(exc))
            return
        self.face_encoder = encoder
        self.identity_registry = PersonRegistry(
            similarity_threshold=self.cfg.reid_threshold,
            ambiguity_margin=self.cfg.reid_margin,
            retention_sec=self.cfg.reid_retention_sec,
            confirmations=2, history_sec=120.0,
            max_feature_age_sec=self.cfg.reid_max_result_age_sec,
        )
        print("ReID ON: SFace / CPU / session Person IDs; uncertain faces stay Identifying.")
        self._event("reid_enabled", mode=self.cfg.reid,
                    threshold=self.cfg.reid_threshold, margin=self.cfg.reid_margin,
                    retention_sec=self.cfg.reid_retention_sec)

    def _reid_worker(self):
        # The encoder is owned by this worker.  No camera, audio or state lock
        # waits for face recognition.  At most one pending frame is retained.
        while not (self.stop_event.is_set() and self.vision_done.is_set() and self.reid_queue.empty()):
            try:
                observed_at, frame, boxes = self.reid_queue.get(timeout=.10)
            except queue.Empty:
                continue
            started = time.perf_counter()
            features = self.face_encoder.encode(frame, boxes)
            self.metrics["reid_seconds"] = time.perf_counter() - started
            self.metrics["reid_runs"] += 1
            self.metrics["reid_features"] += len(features)
            self._event("reid_inference", observed_sec=round(observed_at - self.session_start, 3),
                        encode_sec=self.metrics["reid_seconds"], candidates=len(boxes),
                        feature_count=len(features), track_ids=sorted(features),
                        result_age_sec=time.perf_counter() - observed_at)
            packet = (observed_at, features)
            try:
                self.reid_results.put_nowait(packet)
            except queue.Full:
                try:
                    self.reid_results.get_nowait()
                except queue.Empty:
                    pass
                self.metrics["reid_result_drop"] += 1
                self.reid_results.put_nowait(packet)

    def _update_identities(self, tracked, observed_at, received_at=None):
        """Called by vision under self.lock; all registry mutations happen here."""
        if self.identity_registry is None:
            previous = self.state["identities"]
            self.state["identities"] = {
                tid: {"person_id": tid, "status": "tracking_only", "visible": True,
                      "visible_since": previous.get(tid, {}).get("visible_since", observed_at)}
                for tid in tracked
            }
            return {}, []
        registry = self.identity_registry
        registry.observe(tracked, observed_at)
        received_at = time.perf_counter() if received_at is None else received_at
        rejected = []
        while True:
            try:
                feature_at, features = self.reid_results.get_nowait()
            except queue.Empty:
                break
            # Use actual receipt time for freshness even when face detection
            # itself lags behind capture. Registry time remains the video clock.
            if received_at - feature_at > self.cfg.reid_max_result_age_sec:
                rejected.append({"event": "identity_result_rejected", "time": observed_at,
                                 "observed_at": feature_at, "reason": "feature_too_old",
                                 "track_ids": sorted(features)})
                continue
            registry.update(features, feature_at, now=observed_at)
        self.state["identities"] = registry.snapshot()
        needed = {tid: box for tid, box in tracked.items()
                  if registry.needs_features(tid, observed_at)}
        return needed, registry.pop_events() + rejected

    def _schedule_reid(self, frame, boxes, observed_at):
        if not boxes or observed_at - self._last_reid_request < self.cfg.reid_sample_sec:
            return
        self._last_reid_request = observed_at
        packet = (observed_at, frame.copy(), {tid: np.array(box, copy=True) for tid, box in boxes.items()})
        try:
            self.reid_queue.put_nowait(packet)
        except queue.Full:
            try:
                self.reid_queue.get_nowait()
            except queue.Empty:
                pass
            self.metrics["reid_job_replaced"] += 1
            self.reid_queue.put_nowait(packet)

    def _audio_callback(self, indata, frames, timing, status):
        # callback 안에서는 복사/큐 넣기만. 모델, 파일, state lock을 사용하지 않습니다.
        now = time.perf_counter()
        self.last_callback_wall = now
        if self.stop_event.is_set():
            return
        try:
            overflow = bool(status.input_overflow)
            if overflow:
                self.metrics["audio_overflow"] += 1
            adc, current = float(timing.inputBufferAdcTime), float(timing.currentTime)
            self.metrics["audio_callbacks"] += 1
            self.metrics["audio_adc_time"] = adc if np.isfinite(adc) else None
            self.metrics["audio_current_time"] = current if np.isfinite(current) else None
            self.metrics["audio_callback_frames"] = int(frames)
            if adc > 0 and current > 0 and np.isfinite(adc + current):
                source = "adc"
                observed_offset = now - current
                if self.callback_clock_offset is None:
                    self.callback_clock_offset = observed_offset
                # 콜백 호출 지연이 가장 작은 offset을 사용. 이후 샘플 시계가 작은 jitter를 제거.
                self.callback_clock_offset = min(self.callback_clock_offset, observed_offset)
                t0 = adc + self.callback_clock_offset
            else:
                source = "sample_count_fallback"
                # Some host APIs deliver several 20ms buffers in one burst and
                # provide no ADC timestamp. Re-anchoring EACH buffer to `now`
                # produces alternating ~0/~40ms times and resets VAD/history.
                # Only initialize (or recover from reported input loss) here.
                # Absolute A/V alignment remains approximate in fallback mode.
                if self.callback_next_time is None or overflow:
                    t0 = now - frames / self.input_rate
                    self.metrics["clock_fallback_reanchors"] += 1
                else:
                    t0 = self.callback_next_time
                self.metrics["clock_fallback"] += 1
            previous_source = self.metrics["audio_clock_source"]
            if previous_source != "not_started" and previous_source != source:
                self.metrics["clock_source_switches"] += 1
            self.metrics["audio_clock_source"] = source
            self.callback_next_time = t0 + frames / self.input_rate
            # Callback arrival minus estimated block end, not measured ADC lag.
            self.metrics["audio_callback_age_ms"] = (now - self.callback_next_time) * 1000
            packet = (t0 + self.cfg.audio_video_offset_sec,
                      indata[:, self.cfg.audio_channel].copy(), overflow or self.pending_audio_gap)
            try:
                self.audio_queue.put_nowait(packet)
                self.pending_audio_gap = False
            except queue.Full:
                self.metrics["audio_queue_drop"] += 1
                self.pending_audio_gap = True
        except Exception:
            self.errors.put(("audio_callback", traceback.format_exc()))
            self.stop_event.set()

    def _capture_video(self):
        capture_times = deque(maxlen=50)
        while not self.stop_event.is_set():
            read_started = time.perf_counter()
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if self.stop_event.is_set():
                break
            if not ok:
                raise RuntimeError("카메라 프레임 읽기 실패: USB 연결/카메라 사용 중인 다른 앱을 확인하세요.")
            gap = t - capture_times[-1] if capture_times else None
            capture_times.append(t)
            if len(capture_times) > 1:
                self.metrics["capture_fps"] = (len(capture_times) - 1) / max(t - capture_times[0], .001)
            if gap is not None and gap > self.cfg.max_crop_gap_sec:
                self.metrics["capture_gaps"] += 1
                if self.cfg.debug_attribution:
                    self._event("capture_gap", capture_sec=t - self.session_start,
                                frame_interval_sec=gap, read_duration_sec=t - read_started)
            if not self.cfg.headless:
                with self.lock:
                    self.state.update(frame=frame, capture_time=t)
            packet = (t, frame)
            try:
                self.video_queue.put_nowait(packet)
            except queue.Full:
                try:
                    self.video_queue.get_nowait()
                except queue.Empty:
                    pass
                self.metrics["video_queue_drop"] += 1
                try:
                    self.video_queue.put_nowait(packet)
                except queue.Full:
                    self.metrics["video_queue_drop"] += 1

    def _vision(self):
        detector = LipTracker("vendor/face_landmarker.task", self.cfg.max_faces) if self.cfg.lip_tracking else None
        try:
            self._track_faces(detector)
        finally:
            if detector is not None:
                detector.close()

    def _track_faces(self, lip_detector):
        tracker = BoxTracker(max_age=.8, reentry_age=self.cfg.track_reentry_sec)
        recent_boxes = defaultdict(lambda: deque(maxlen=5))
        processed_times = deque(maxlen=50)
        while not self.stop_event.is_set() or not self.video_queue.empty():
            try:
                t, frame = self.video_queue.get(timeout=.10)
            except queue.Empty:
                continue
            # 늦게 따라가는 검출보다 새 프레임을 처리. 실제 시각 간격은 이후 ASD가 검사합니다.
            while self.video_queue.qsize() > 1:
                t, frame = self.video_queue.get_nowait()
                self.metrics["video_queue_drop"] += 1
            vision_started = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detector_started = time.perf_counter()
            with torch.inference_mode():
                detected = self.detector.detect_faces(rgb, conf_th=self.cfg.face_confidence,
                                                      scales=list(self.cfg.detection_scales))
            detector_finished = time.perf_counter()
            boxes = []
            small = 0
            h, w = frame.shape[:2]
            for box in detected:
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                if min(x2 - x1, y2 - y1) < self.cfg.min_face_px:
                    small += 1
                    continue
                boxes.append((x1, y1, x2, y2))
            tracked = tracker.update(boxes[:self.cfg.max_faces], t)
            lips, lip_observations = lip_detector.update(rgb, tracked, t) if lip_detector is not None else ({}, {})
            crops = {}
            for tid, box in tracked.items():
                recent_boxes[tid].append(box)
                smooth_box = np.median(np.asarray(recent_boxes[tid]), axis=0)
                crops[tid] = standard_crop(frame, smooth_box)
            with self.lock:
                reid_boxes, identity_events = self._update_identities(tracked, t)
                # max_faces로 빠진 후보도 비교 누락임을 남깁니다(-1 sentinel).
                present_ids = set(tracked)
                if len(boxes) > self.cfg.max_faces or small:
                    present_ids.add(-1)
                self.face_presence.append((t, present_ids))
                while self.face_presence and self.face_presence[0][0] < t - 15:
                    self.face_presence.popleft()
                for tid, crop in crops.items():
                    self.face_history[tid].append((t, crop))
                for tid in list(self.face_history):
                    hist = self.face_history[tid]
                    while hist and hist[0][0] < t - 15:
                        hist.popleft()
                    if not hist:
                        del self.face_history[tid]
                        recent_boxes.pop(tid, None)
                if lip_detector is not None:
                    self.lip_history.append((t, present_ids, lip_observations))
                    while self.lip_history and self.lip_history[0][0] < t - 45:
                        self.lip_history.popleft()
                self.state.update(tracked=tracked, lips=lips, video_time=t)
            vision_finished = time.perf_counter()
            self.metrics["detector_ms"] = (detector_finished - detector_started) * 1000
            self.metrics["vision_ms"] = (vision_finished - vision_started) * 1000
            if self.cfg.debug_attribution and (
                    vision_finished - t > self.cfg.max_crop_gap_sec
                    or vision_finished - vision_started > self.cfg.max_crop_gap_sec):
                self._event("vision_delay", frame_sec=t - self.session_start,
                            processing_start_sec=vision_started - self.session_start,
                            processing_end_sec=vision_finished - self.session_start,
                            queue_age_sec=vision_started - t,
                            detector_ms=self.metrics["detector_ms"], vision_ms=self.metrics["vision_ms"],
                            tracked_count=len(tracked), small_faces=small)
            # File IO and encoding never run while holding self.lock.
            for event in identity_events:
                event = dict(event)
                name = event.pop("event", "identity_update")
                if "time" in event:
                    event["observed_sec"] = round(event.pop("time") - self.session_start, 3)
                if "observed_at" in event:
                    event["feature_sec"] = round(event.pop("observed_at") - self.session_start, 3)
                self._event(name, **event)
            if self.identity_registry is not None:
                self._schedule_reid(frame, reid_boxes, t)
            processed_times.append(time.perf_counter())
            if len(processed_times) > 1:
                self.metrics["vision_fps"] = (len(processed_times) - 1) / max(processed_times[-1] - processed_times[0], .001)
            self.metrics["small_faces"] = small

    def _asd_worker(self):
        fps = 25.0
        window_frames = round(self.cfg.asd_window_sec * fps)
        last_end = -np.inf
        self.asd_watermark = -np.inf
        while not self.stop_event.is_set():
            with self.lock:
                audio_end = self.audio_history.latest_end
                video_end = self.state["video_time"]
            if not audio_end or not video_end:
                self.stop_event.wait(.020)
                continue
            end = np.floor(min(audio_end, video_end) * fps) / fps
            if end - last_end < self.cfg.asd_interval_sec - .001:
                self.stop_event.wait(.020)
                continue
            start = end - window_frames / fps
            times = start + (np.arange(window_frames) + .5) / fps
            with self.lock:
                audio = self.audio_history.slice(start, end)
                histories = {tid: list(hist) for tid, hist in self.face_history.items()
                             if hist and hist[-1][0] >= start}
                presence = list(self.face_presence)
                lip_history = [(t, motion) for t, _, motion in self.lip_history
                               if start - .1 <= t <= end + .1]
            trace = {"window_start_sec": start - self.session_start,
                     "window_end_sec": end - self.session_start,
                     "audio_latest_sec": audio_end - self.session_start,
                     "video_latest_sec": video_end - self.session_start,
                     "audio_offset_sec": self.cfg.audio_video_offset_sec}
            if audio is None:
                last_end = end
                self.asd_watermark = end - .04
                self.metrics["asd_skips"] += 1
                if self.cfg.debug_attribution:
                    self._event("asd_window", status="audio_window_unavailable", **trace)
                self.stop_event.wait(.020)
                continue
            # Whisper용 [-1,1] → 공식 ASD 학습과 같은 int16 스케일의 MFCC 입력.
            mfcc = python_speech_features.mfcc(np.clip(audio, -1, 1) * 32768.0,
                                              samplerate=16000, numcep=13,
                                              winlen=.025, winstep=.010)
            # 1초는 보통99 MFCC. 100개를 기다리지 않고, 같은 시작점에서 4:1로 정렬.
            n = min(window_frames, len(mfcc) // 4)
            if n < 8:
                last_end = end
                self.metrics["asd_skips"] += 1
                if self.cfg.debug_attribution:
                    self._event("asd_window", status="too_few_audio_features", audio_feature_frames=len(mfcc), **trace)
                continue
            times = times[:n]
            batches = {}
            crop_details = {}
            for tid, hist in histories.items():
                detail = {} if self.cfg.debug_attribution else None
                crops = select_timed_crops(hist, times, self.cfg.max_crop_gap_sec,
                                          self.cfg.min_unique_crop_ratio, diagnostics=detail)
                if detail is not None:
                    crop_details[tid] = detail
                if crops is not None:
                    batches[tid] = crops
            scores = {}
            logits_summary = {}
            if batches:
                started = time.perf_counter()
                with torch.inference_mode():
                    a = torch.from_numpy(mfcc[:4 * n].astype(np.float32)).unsqueeze(0).to(self.model_device)
                    ae = self.asd.model.forward_audio_frontend(a)
                    if self.cfg.asd_model == "talknet":
                        identities = list(batches)
                        visual = torch.cat([
                            self.asd.model.forward_visual_frontend(
                                torch.from_numpy(crops).unsqueeze(0).to(self.model_device))
                            for crops in batches.values()
                        ], dim=0)
                        audio = ae.expand(len(identities), -1, -1)
                        audio, visual = self.asd.model.forward_cross_attention(audio, visual)
                        features = self.asd.model.forward_audio_visual_backend(audio, visual)
                        logits = self.asd.lossAV.FC(features)
                        # Compare speaking against non-speaking for each face.
                        frame_scores = (logits[:, 1] - logits[:, 0]).reshape(len(identities), n)
                        scores.update(zip(identities, frame_scores.cpu().numpy()))
                        if self.cfg.debug_attribution:
                            raw = logits.detach().cpu().numpy().reshape(len(identities), n, 2)
                            logits_summary = {
                                tid: {"not_speaking": finite_score_summary(raw[index, :, 0]),
                                      "speaking": finite_score_summary(raw[index, :, 1]),
                                      "difference": finite_score_summary(scores[tid])}
                                for index, tid in enumerate(identities)
                            }
                    else:
                        for tid, crops in batches.items():
                            v = torch.from_numpy(crops).unsqueeze(0).to(self.model_device)
                            ve = self.asd.model.forward_visual_frontend(v)
                            out = self.asd.model.forward_audio_visual_backend(ae, ve)
                            pred = np.asarray(self.asd.lossAV(out, labels=None), dtype=np.float64).reshape(-1)
                            if len(pred) != n:
                                raise RuntimeError(f"ASD 출력 길이 불일치: {len(pred)} != {n}.")
                            scores[tid] = pred
                if lip_history:
                    observations = {tid: [(t, frame.get(tid, np.nan)) for t, frame in lip_history]
                                    for tid in scores}
                    scores = support_scores(scores, observations, times)
                with self.lock:
                    # 겹친 창에서 일부 얼굴이 사라져도 이미 확정한 과거 증거를 덮어쓰지 않음.
                    # 마지막120ms는 미래 문맥을 조금 더 받은 다음 창에서 확정합니다.
                    publication = {}
                    complete, rejected_count = publish_asd_scores(
                        self.score_history, times, scores, presence, publish_end=end - .12,
                        diagnostics=publication)
                    self.metrics["incomplete_candidate_bins"] += rejected_count
                    self.metrics["asd_published_bins"] += publication["published_bins"]
                    self.state["scores"] = ({tid: float(np.mean(sc[-3:])) for tid, sc in scores.items()}
                                             if complete[-3:].all() else {})
                    self.state["score_time"] = float(times[-1])
                    evidence_latest = self.score_history.latest_time
                self.metrics["asd_runs"] += 1
                self._event("asd_inference", duration_ms=(time.perf_counter() - started) * 1000,
                            faces=len(scores), published_bins=publication["published_bins"],
                            incomplete_bin_attempts=rejected_count)
                if self.cfg.debug_attribution:
                    self._event("asd_window", status="scored", **trace,
                                publish_before_sec=end - .12 - self.session_start,
                                evidence_latest_sec=evidence_latest - self.session_start if evidence_latest else None,
                                crop_details=crop_details, publication=publication,
                                score_summary={tid: finite_score_summary(values) for tid, values in scores.items()},
                                logits_summary=logits_summary)
            else:
                # 새 증거가 없다고 이전에 얻은 유효한 과거 증거를 지우지 않습니다.
                with self.lock:
                    self.state["scores"] = {}
                self.metrics["asd_skips"] += 1
                if self.cfg.debug_attribution:
                    visible = visible_candidates(presence, times)
                    self._event("asd_window", status="no_usable_face_crops", **trace,
                                crop_details=crop_details,
                                visible_track_ids=sorted(set().union(*visible) if visible else set()))
            self.metrics["asd_faces"] = len(batches)
            self.asd_watermark = float(end - .12)
            last_end = end

    def _queue_utterance(self, utterance):
        self.audio_counter += 1
        stem = f"utterance_{self.audio_counter:05d}"
        wav_path = ""
        if self.cfg.save_utterance_audio:
            path = self.session_dir / f"{stem}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(utterance.pcm)
            wav_path = str(path)
        metadata = {"start_sec": utterance.start - self.session_start,
                    "end_sec": utterance.end - self.session_start,
                    "reason": utterance.reason, "wav": wav_path,
                    "voiced_intervals": [(a - self.session_start, b - self.session_start)
                                         for a, b in utterance.voiced_intervals]}
        self._event("utterance", **metadata)
        try:
            self.utterance_queue.put_nowait((utterance, wav_path))
        except queue.Full:
            self.metrics["asr_skipped"] += 1
            self._event("asr_queue_full", **metadata)
            print("[ASR 대기열 초과] 해당 구간은 events.jsonl에 기록했습니다:", wav_path)

    def _audio_process(self):
        converter = Audio20msConverter(self.input_rate)
        vad = webrtcvad.Vad(self.cfg.vad_mode)
        segmenter = VadSegmenter(frame_ms=20, end_silence_sec=self.cfg.silence_sec,
                                 max_utterance_sec=self.cfg.max_utterance_sec)
        received_any = False

        def consume(t, samples, discontinuity):
            nonlocal received_any
            if discontinuity and received_any:
                self.metrics["audio_gap"] += 1
                for u in segmenter.flush():
                    self._queue_utterance(u)
                with self.lock:
                    self.audio_history = TimedAudioBuffer(16000, keep_seconds=45)
                self._event("audio_discontinuity", start_sec=t - self.session_start)
            received_any = True
            x = np.clip(samples, -1, 1).astype(np.float32)
            rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-10))
            self.metrics["rms_db"] = rms_db
            self.metrics["clipping_pct"] = 100 * float(np.mean(np.abs(x) >= .99))
            pcm = (x * 32767).astype("<i2").tobytes()
            is_speech = vad.is_speech(pcm, 16000) and rms_db >= self.cfg.vad_rms_floor_db
            with self.lock:
                self.audio_history.add(t, x)
            for u in segmenter.feed(t, pcm, is_speech):
                self._queue_utterance(u)

        while not self.stop_event.is_set() or not self.audio_queue.empty():
            try:
                t0, x, overflow = self.audio_queue.get(timeout=.10)
            except queue.Empty:
                continue
            for converted in converter.feed(t0, x, overflow):
                consume(*converted)
        for converted in converter.flush():
            consume(*converted)
        for u in segmenter.flush():
            self._queue_utterance(u)

    def _transcribe(self):
        while not (self.stop_event.is_set() and self.audio_done.is_set() and self.utterance_queue.empty()):
            try:
                utterance, wav_path = self.utterance_queue.get(timeout=.10)
            except queue.Empty:
                continue
            age = time.perf_counter() - utterance.end
            if age > self.cfg.max_asr_queue_age_sec and not self.stop_event.is_set():
                self.metrics["asr_skipped"] += 1
                self._event("asr_queue_too_old", age_sec=age, wav=wav_path)
                continue
            with self.lock:
                self.state["status"] = "Transcribing (capture continues)"
            audio = np.frombuffer(utterance.pcm, dtype="<i2").astype(np.float32) / 32768.0
            started = time.perf_counter()
            # Whisper는 이 worker만 사용. ASD와 공유하는 전역 GPU mutex는 없습니다.
            with torch.inference_mode():
                result = self.stt.transcribe(
                    audio, language=self.cfg.language, fp16=str(self.stt_device).startswith("cuda"),
                    beam_size=self.cfg.beam_size, temperature=0.0,
                    condition_on_previous_text=False, initial_prompt=self.cfg.initial_prompt,
                    word_timestamps=True, verbose=None,
                    no_speech_threshold=self.cfg.asr_max_no_speech,
                    logprob_threshold=-1.0, compression_ratio_threshold=2.4,
                )
            elapsed = time.perf_counter() - started
            self.metrics["asr_seconds"] = elapsed
            self.metrics["asr_rtf"] = elapsed / max(len(audio) / 16000, .001)
            # 처리 watermark는 crop 누락을 포함합니다. 실제 얼굴 관측이 있는
            # 미증거 행이 있을 때만 기존 전체 대기 예산 안에서 재평가합니다.
            voice_end = max((b for _, b in utterance.voiced_intervals), default=utterance.end)

            def evaluate_attribution():
                trace = [] if self.cfg.debug_attribution else None
                with self.lock:
                    observed_presence = list(self.face_presence)
                    presence = observed_presence if self.cfg.assume_single_speaker else ()
                    lip_samples = (
                        [(t, ids, motion) for t, ids, motion in self.lip_history
                         if utterance.start <= t <= utterance.end]
                        if self.cfg.lip_fallback else ()
                    )
                    rows, rejected = attribute_result(result, utterance, self.score_history, self.cfg,
                                                      presence, lip_samples, diagnostics=trace)
                    observed_candidates = has_observed_face_candidates(rows, observed_presence)
                return AttributionSnapshot(rows, rejected, trace, observed_candidates)

            waited = wait_for_attribution(
                evaluate_attribution, watermark=lambda: getattr(self, "asd_watermark", -np.inf),
                voice_end=voice_end, wait_seconds=self.cfg.asd_wait_sec,
                stop_event=self.stop_event, clock=time.perf_counter)
            rows, rejected = waited.snapshot.rows, waited.snapshot.rejected
            attribution_trace = waited.snapshot.diagnostics
            wait_detail = waited.diagnostic_data()
            identity_started = time.perf_counter()
            with self.lock:
                for row in rows:
                    # Capture the identity for the speech's historical interval,
                    # once, after all retries, not from the current visible face.
                    row.update(identity_for_row(row, self.identity_registry))
            attribution_elapsed = waited.evaluation_seconds + time.perf_counter() - identity_started
            if attribution_trace is not None:
                self._event("attribution_detail", monotonic_origin=self.session_start,
                            utterance_start_sec=utterance.start - self.session_start,
                            utterance_end_sec=utterance.end - self.session_start,
                            phrases=attribution_trace, evidence_wait=wait_detail,
                            output_rows=[{"start_sec": row["start"] - self.session_start,
                                          "end_sec": row["end"] - self.session_start,
                                          "track_id": row["track_id"], "person_id": row["person_id"],
                                          "identity_status": row["identity_status"],
                                          "reason": row["decision"].reason} for row in rows])
            self._event("caption_timing", end_to_asr_ms=round(age * 1000),
                        asr_ms=round(elapsed * 1000),
                        asd_wait_ms=round(waited.wait_seconds * 1000),
                        attribution_ms=round(attribution_elapsed * 1000),
                        evidence_wait=wait_detail,
                        wav=wav_path, input_sec=len(audio) / 16000,
                        returned_segments=len(result.get("segments", [])),
                        attributed=sum(row["decision"].speaker_id is not None for row in rows),
                        rejected_reasons=[item["reason"] for item in rejected],
                        unknown_reasons=[row["decision"].reason for row in rows
                                         if row["decision"].speaker_id is None])
            for detail in rejected:
                self._event("asr_rejected", wav=wav_path, **detail)
            for row in rows:
                self._publish(row, wav_path)
            if not rows:
                segments = result.get("segments", [])
                quality_rejections = sum(item["reason"] == "low_asr_quality" for item in rejected)
                detail_reason = ("no_segments_returned" if not segments else
                                 "all_segments_quality_rejected" if quality_rejections == len(segments) else
                                 "no_rows_after_filters")
                self._event("asr_no_accepted_text", wav=wav_path, detail_reason=detail_reason,
                            returned_segments=len(segments), quality_rejections=quality_rejections,
                            rejected_reasons=[item["reason"] for item in rejected])
            with self.lock:
                self.state["status"] = "Running"

    def _publish(self, row, wav_path):
        now = time.perf_counter()
        decision = row["decision"]
        tid, text = decision.speaker_id, row["text"]
        person_id = row["person_id"]
        identity_status = row["identity_status"]
        label = identity_label(person_id, tid)
        def fmt(value):
            return f"{value:.3f}" if np.isfinite(value) else ""
        record = [f"{row['start'] - self.session_start:.3f}", f"{row['end'] - self.session_start:.3f}",
                  label, text, decision.reason, fmt(decision.score), fmt(decision.margin),
                  fmt(decision.coverage), fmt(decision.agreement), fmt(row["logprob"]),
                  f"{now - row['end']:.3f}", wav_path,
                  tid if tid is not None else "", person_id if person_id is not None else "", identity_status]
        with self.log_lock:
            with self.csv_path.open("a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(record)
            with (self.session_dir / "transcripts.txt").open("a", encoding="utf-8") as f:
                f.write(f"[{record[0]}–{record[1]}s] {label}: {text} ({decision.reason})\n")
        with self.lock:
            self.state["bubbles"] = {key: value for key, value in self.state["bubbles"].items()
                                     if value["expires"] > now}
            if tid is not None:
                old = self.state["bubbles"].get(tid)
                display_text = text
                same_appearance = (old is not None and old["person_id"] == person_id
                                   and bubble_matches(old, self.state["identities"].get(tid), now))
                if same_appearance and now - old["updated"] < 1.0 and old["speech_end"] <= row["start"]:
                    display_text = (old["text"] + " " + text)[-220:]
                # A delayed older utterance must not overwrite a newer bubble.
                if old is None or old["speech_end"] <= row["end"]:
                    self.state["bubbles"][tid] = {"text": display_text, "expires": now + self.cfg.bubble_seconds,
                                                "updated": now, "speech_start": row["start"],
                                                "speech_end": row["end"], "person_id": person_id,
                                                "identity_status": identity_status,
                                                "first_display_at": None}
            # Attribution may preserve separate word intervals when the spaces
            # between them have no ASD evidence.  Coalesce their *display* only;
            # the rows, Decisions and historical person IDs above stay intact.
            captions = self.state["global_captions"]
            caption = {"tid": tid, "person_id": person_id, "text": text,
                       "speech_start": row["start"], "speech_end": row["end"],
                       "identity_status": identity_status,
                       "expires": now + self.cfg.bubble_seconds,
                       "reason": decision.reason,
                       "caption_group": row.get("caption_group"),
                       "caption_index": row.get("caption_index")}
            previous = captions[-1] if captions else None
            join = (previous is not None and previous["expires"] > now
                    and caption["caption_group"] is not None
                    and previous.get("caption_group") == caption["caption_group"]
                    and isinstance(previous.get("caption_index"), int)
                    and caption["caption_index"] == previous["caption_index"] + 1
                    and tid is not None and previous["tid"] == tid
                    and previous["person_id"] == person_id
                    and previous["identity_status"] == identity_status
                    and previous["speech_end"] <= row["start"])
            if join and self.identity_registry is not None:
                # Equal IDs alone cannot join separate appearances or bindings.
                # Read historical continuity only; never replace a row's saved
                # identity with the identity of a face visible at publish time.
                join = (person_id is not None and
                        self.identity_registry.person_for_interval(
                            tid, previous["speech_start"], row["end"]) == person_id)
            if join:
                caption["text"] = previous["text"] + " " + text
                caption["speech_start"] = previous["speech_start"]
                captions[-1] = caption
            else:
                captions.append(caption)
        print(f"[{record[0]}–{record[1]}s] {label}: {text} [{decision.reason}]")

    def _draw(self, frame, tracked, identities, lips, scores, score_time, bubbles, captions, status, now):
        palette = [(255, 150, 50), (0, 160, 255), (210, 70, 210), (210, 180, 0), (0, 190, 180), (130, 90, 255)]
        active = None
        if now - score_time < .65 and scores:
            ranked = sorted(scores.items(), key=lambda p: p[1], reverse=True)
            gap = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else np.inf
            if ranked[0][1] > self.cfg.asd_min_score and gap >= self.cfg.asd_min_margin:
                active = ranked[0][0]
        for tid, box in tracked.items():
            x1, y1, x2, y2 = map(int, box)
            person_id = identities.get(tid, {}).get("person_id")
            base_color = palette[(person_id - 1) % len(palette)] if person_id is not None else (150, 150, 150)
            color = (0, 220, 0) if tid == active else base_color
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if tid == active else 2)
            lip = lips.get(tid)
            if lip is not None:
                points, motion, held = lip
                for point in points:
                    cv2.circle(frame, tuple(point), 2, (140, 140, 140) if held else (50, 240, 240), -1)
            score_label = f"{scores[tid]:.1f}" if tid in scores and now - score_time < .65 else "NA"
            lip_label = ""
            if self.cfg.lip_tracking:
                if lip is not None and held:
                    lip_label = " Lip=HOLD"
                else:
                    lip_label = f" Lip={motion:.2f}" if lip is not None and np.isfinite(motion) else " Lip=NA"
            label = identity_label(person_id, tid)
            if self.cfg.show_track_id and person_id is not None:
                label += f" (T{tid})"
            cv2.putText(frame, f"{label} ASD={score_label}{lip_label}", (max(0, x1), min(frame.shape[0] - 8, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, .50, color, 1, cv2.LINE_AA)
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        width, height = pil.size
        occupied = []
        for tid, box in sorted(tracked.items(), key=lambda p: p[1][0]):
            bubble = bubbles.get(tid)
            if not bubble_matches(bubble, identities.get(tid), now):
                continue
            person_id = bubble["person_id"]
            text = f"{identity_label(person_id, tid, korean=True)}: {bubble['text']}"
            lines = wrap_pixel_text(draw, text, self.font, min(340, width - 24), max_lines=4)
            tw = max(draw.textbbox((0, 0), line, font=self.font)[2] for line in lines)
            bw, bh = int(tw + 20), 25 * len(lines) + 16
            center_x = (box[0] + box[2]) / 2
            x = int(np.clip(center_x - bw / 2, 4, max(4, width - bw - 4)))
            y = int(box[1] - bh - 8)
            if y < 70:
                y = int(box[3] + 27)
            y = int(np.clip(y, 70, max(70, height - bh - 90)))
            for other in occupied:
                if x < other[2] and x + bw > other[0] and y < other[3] and y + bh > other[1]:
                    y = min(other[3] + 4, max(70, height - bh - 90))
            occupied.append((x, y, x + bw, y + bh))
            bgr = palette[(person_id - 1) % len(palette)] if person_id is not None else (150, 150, 150)
            rgb = (bgr[2], bgr[1], bgr[0])
            draw.rounded_rectangle((x, y, x + bw, y + bh), radius=8, fill=(248, 248, 248), outline=rgb, width=3)
            for i, line in enumerate(lines):
                draw.text((x + 10, y + 6 + i * 25), line, fill=(20, 20, 20), font=self.font)
            # 색상/ID에 더해 얼굴 위쪽 중심까지 연결선을 표시합니다.
            anchor_y = box[1] if y < box[1] else box[3]
            draw.line((int(center_x), int(anchor_y), x + bw // 2, y + bh if y < box[1] else y), fill=rgb, width=2)
        common = [c for c in captions if c["expires"] > now]
        visible_people = {identities.get(tid, {}).get("person_id") for tid in tracked}
        y = height - 70
        for caption in common[-2:]:
            tid = caption["tid"]
            person_id = caption["person_id"]
            label = identity_label(person_id, tid, korean=True)
            if person_id is not None and person_id not in visible_people:
                label += " (현재 화면 밖)"
            elif tid is not None and (tid not in tracked or
                    caption["speech_start"] < identities.get(tid, {}).get("visible_since", float("-inf")) or
                    (person_id is not None and person_id != identities.get(tid, {}).get("person_id"))):
                label += " (이전 등장 구간)"
            text = wrap_pixel_text(draw, f"{label}: {caption['text']}", self.font, width - 32, max_lines=1)[0]
            draw.rectangle((5, y - 2, width - 5, y + 29), fill=(30, 30, 30))
            draw.text((12, y), text, fill=(255, 255, 255), font=self.font)
            y += 33
        draw.rectangle((0, 0, width, 64), fill=(20, 25, 30))
        m = self.metrics
        identity_mode = "ReID ON" if self.identity_registry is not None else "ReID OFF (tracking only)"
        info1 = f"{status} | {identity_mode} | Audio {m['rms_db']:.0f} dBFS | clip {m['clipping_pct']:.1f}% | vision {m['vision_fps']:.1f}fps"
        info2 = f"ASD runs {m['asd_runs']} / faces {m['asd_faces']} | ASR queue {self.utterance_queue.qsize()} RTF {m['asr_rtf']:.2f} | overflow {m['audio_overflow']} drop {m['audio_queue_drop']}"
        draw.text((10, 3), info1, fill=(230, 235, 240), font=self.font)
        draw.text((10, 31), info2, fill=(255, 215, 110), font=self.font)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def request_stop(self):
        self.stop_event.set()

    def has_live_threads(self):
        return any(t.is_alive() for t in self.threads)

    def run(self):
        self._load_models()
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(self.cfg.video_device, backend)
        stream = None
        window = f"Speaker Tracking - {self.cfg.asd_model} - Q: quit"
        failed = None
        try:
            if not self.cap.isOpened():
                raise RuntimeError(f"카메라 {self.cfg.video_device}번을 열 수 없습니다.")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.video_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.video_height)
            self.cap.set(cv2.CAP_PROP_FPS, 25)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            stream = sd.InputStream(device=self.cfg.audio_device, samplerate=self.input_rate,
                                    channels=self.audio_channels, blocksize=self.input_rate // 50,
                                    dtype="float32", callback=self._audio_callback, latency="high")
            self.config_data["audio_stream_latency_sec"] = float(stream.latency)
            self.session_start = time.perf_counter()
            self.session_wall = time.time()
            self.config_data["session_clock_state"] = "capture_start"
            self._write_config()
            self._event("capture_start", wall_epoch=self.session_wall)
            self._start_thread("capture", self._capture_video)
            if self.identity_registry is not None:
                self._start_thread("reid", self._reid_worker)
            self._start_thread("vision", self._vision)
            self._start_thread("audio", self._audio_process)
            self._start_thread("asd", self._asd_worker)
            self._start_thread("asr", self._transcribe)
            stream.start()
            if not self.cfg.headless:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            with self.lock:
                self.state["status"] = "Running"
            last_diagnostics = time.perf_counter()
            last_rendered = None
            shown_updates = {}
            bubble_monitor = BubbleVisibilityMonitor() if self.cfg.debug_attribution else None
            while not self.stop_event.is_set():
                if not self.errors.empty():
                    name, detail = self.errors.get_nowait()
                    raise RuntimeError(f"{name} worker 실패:\n{detail}")
                if not stream.active:
                    raise RuntimeError("오디오 stream이 중단되었습니다. 입력 장치/권한을 확인하세요.")
                last_audio = self.last_callback_wall or self.session_start
                if time.perf_counter() - last_audio > 5:
                    raise RuntimeError("5초 동안 오디오 callback이 없습니다. 입력 장치를 확인하세요.")
                if self.cfg.headless:
                    self.stop_event.wait(.05)
                else:
                    lifetime_events = []
                    with self.lock:
                        frame = self.state["frame"]
                        capture_time = self.state["capture_time"]
                        video_time = self.state["video_time"]
                        tracking_age = capture_time - video_time
                        tracked = dict(self.state["tracked"]) if tracking_age <= .35 else {}
                        identities = dict(self.state["identities"])
                        lips = self.state["lips"]
                        scores = dict(self.state["scores"])
                        score_time = self.state["score_time"]
                        has_new_frame = frame is not None and frame is not last_rendered
                        if has_new_frame:
                            render_started = time.perf_counter()
                            # Publish and first-display transitions share this
                            # lock: an older snapshot cannot extend a newer row.
                            extended_bubbles, lifetime_events = start_visible_bubble_lifetimes(
                                self.state["bubbles"], tracked, identities, render_started,
                                self.cfg.bubble_seconds, tracking_age)
                            self.state["bubbles"] = extended_bubbles
                        bubbles = dict(self.state["bubbles"])
                        captions = list(self.state["global_captions"])
                        status = self.state["status"]
                    if has_new_frame:
                        last_rendered = frame
                        rendered = self._draw(frame.copy(), tracked, identities, lips, scores, score_time, bubbles, captions,
                                              status, render_started)
                        cv2.imshow(window, rendered)
                    key = cv2.waitKey(10) & 0xff
                    if has_new_frame:
                        # Observe display completion before diagnostic file IO.
                        display_observed_at = time.perf_counter()
                        if bubble_monitor is not None:
                            for lifetime in lifetime_events:
                                lifetime = dict(lifetime)
                                event_name = lifetime.pop("event")
                                self._event(event_name, monotonic_origin=self.session_start,
                                            render_sec=render_started - self.session_start, **lifetime)
                            for visibility in bubble_monitor.observe(
                                    bubbles, tracked, identities, render_started, tracking_age):
                                visibility = dict(visibility)
                                event_name = visibility.pop("event")
                                self._event(event_name, monotonic_origin=self.session_start,
                                            render_sec=render_started - self.session_start,
                                            capture_sec=capture_time - self.session_start,
                                            video_sec=video_time - self.session_start, **visibility)
                        shown_updates = {tid: updated for tid, updated in shown_updates.items()
                                         if tid in bubbles and bubbles[tid]["expires"] > render_started}
                        for tid, bubble in bubbles.items():
                            if (tid in tracked and bubble_matches(bubble, identities.get(tid), render_started)
                                    and bubble["updated"] > shown_updates.get(tid, 0)):
                                shown_updates[tid] = bubble["updated"]
                                self._event("bubble_display", speaker=identity_label(bubble["person_id"], tid),
                                            track_id=tid, person_id=bubble["person_id"],
                                            identity_status=bubble["identity_status"],
                                            display_sec=display_observed_at - self.session_start,
                                            latency_sec=display_observed_at - bubble["speech_end"])
                    if key == ord("q") or (frame is not None and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1):
                        break
                if time.perf_counter() - last_diagnostics >= 5:
                    with self.lock:
                        identity_diagnostics = {tid: dict(info) for tid, info in self.state["identities"].items()
                                                if info.get("visible", True)}
                        face_geometry = {tid: {"width_px": round(float(box[2] - box[0]), 1),
                                               "height_px": round(float(box[3] - box[1]), 1)}
                                         for tid, box in self.state["tracked"].items()}
                    self._event("diagnostics", **self.metrics, asr_queue=self.utterance_queue.qsize(),
                                identities=identity_diagnostics, face_geometry=face_geometry)
                    last_diagnostics = time.perf_counter()
        except KeyboardInterrupt:
            print("중단 요청을 받았습니다. 수집을 닫고 마지막 발화를 정리합니다.")
        except Exception as exc:
            failed = exc
        finally:
            # 먼저 callback을 닫고 → 소비 큐 배출 → 마지막 발화 처리 → worker 합류.
            if self.threads:
                print("수집을 종료하고 남은 발화를 정리합니다. 잠시 기다려 주세요.")
            if stream is not None:
                try:
                    stream.stop()
                except Exception as exc:
                    self._event("audio_stop_error", detail=str(exc))
                try:
                    stream.close()
                except Exception as exc:
                    self._event("audio_close_error", detail=str(exc))
            self.stop_event.set()
            self.cap.release()
            if not self.cfg.headless:
                cv2.destroyAllWindows()
            deadline = time.perf_counter() + 30
            for thread in self.threads:
                thread.join(timeout=max(0, deadline - time.perf_counter()))
            alive = [thread.name for thread in self.threads if thread.is_alive()]
            while not self.errors.empty():
                name, detail = self.errors.get_nowait()
                print(f"[{name}]\n{detail}")
                if failed is None:
                    failed = RuntimeError(f"{name} worker 오류. 위 traceback을 확인하세요.")
            self._event("session_end", **self.metrics, still_running=alive,
                        pending_asr=self.utterance_queue.qsize())
            print("결과 폴더:", self.session_dir)
            if alive:
                print("아직 처리 중인 worker:", alive)
                print("완료되기 전에는 재실행하지 마세요. 장치 호출이 계속 멈춰 있으면 커널을 재시작하세요.")
            if failed is not None:
                raise failed


def wrap_pixel_text(draw, text, font, max_width, max_lines=4):
    lines, current = [], ""
    for char in text.replace("\n", " "):
        test = current + char
        if current and draw.textlength(test, font=font) > max_width:
            lines.append(current)
            current = char
        else:
            current = test
    if current:
        lines.append(current)
    lines = lines or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and draw.textlength(lines[-1] + "…", font=font) > max_width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "…"
    return lines


def single_visible_id(presence, start, end):
    """Require consistent single-face visibility for the whole word interval."""
    times = np.linspace(start, end, max(3, int(np.ceil((end - start) / .05)) + 1))
    candidates = visible_candidates(presence, times)
    first = candidates[0]
    if len(first) == 1 and -1 not in first and all(ids == first for ids in candidates):
        return next(iter(first))
    return None


def choose_speaker(timeline, cfg, presence, start, end):
    decision = timeline.choose(start, end, min_score=cfg.asd_min_score,
                               min_margin=cfg.asd_min_margin,
                               min_coverage=cfg.asd_min_coverage,
                               min_agreement=cfg.asd_min_agreement)
    if decision.speaker_id is None and cfg.assume_single_speaker:
        speaker_id = single_visible_id(presence, start, end)
        if speaker_id is not None:
            return Decision(speaker_id, "assumed_single_visible")
    return decision


def phrase_rows(words, timeline, cfg, presence, logprob, lip_samples=(), diagnostics=None):
    """Keep supported speech spans without labeling unsupported words by majority."""
    detail = {} if diagnostics is not None else None
    rows = attribute_phrase(words, lambda start, end: choose_speaker(timeline, cfg, presence, start, end),
                            logprob, lip_samples=lip_samples, diagnostics=detail)
    # Every call is one phrase in one utterance.  A fresh primitive token also
    # keeps distinct utterances separate when their timestamps happen to match.
    caption_group = uuid4().hex
    for index, row in enumerate(rows):
        row.update(caption_group=caption_group, caption_index=index)
    if diagnostics is not None:
        diagnostics.append(detail)
    return rows


def attribute_result(result, utterance, timeline, cfg, presence=(), lip_samples=(), diagnostics=None):
    """Whisper 상대 단어시각 + 원래 PCM 시작시각 → 과거 ASD 증거. 현재 bbox는 읽지 않음."""
    rows, rejected = [], []
    for segment in result.get("segments", []):
        logprob = float(segment.get("avg_logprob", float("nan")))
        no_speech = float(segment.get("no_speech_prob", 0))
        compression = float(segment.get("compression_ratio", 0))
        failed_checks = []
        if np.isfinite(logprob) and logprob < cfg.asr_min_logprob:
            failed_checks.append("avg_logprob")
        if no_speech > cfg.asr_max_no_speech and np.isfinite(logprob) and logprob < -1.0:
            failed_checks.append("no_speech_with_low_logprob")
        if compression > 2.4:
            failed_checks.append("compression_ratio")
        if failed_checks:
            rejected.append({"reason": "low_asr_quality", "text": segment.get("text", ""),
                             "avg_logprob": logprob if np.isfinite(logprob) else None,
                             "no_speech_prob": no_speech if np.isfinite(no_speech) else None,
                             "compression_ratio": compression if np.isfinite(compression) else None,
                             "failed_checks": failed_checks})
            continue
        words = segment.get("words") or [{"start": segment.get("start", 0),
                                           "end": segment.get("end", utterance.end - utterance.start),
                                           "word": segment.get("text", "")}]
        phrase = []
        for word in words:
            token = str(word.get("word", ""))
            if not token.strip():
                continue
            start = max(utterance.start, utterance.start + float(word.get("start", 0)))
            end = min(utterance.end, utterance.start + float(word.get("end", 0)))
            if not np.isfinite(start + end) or end <= utterance.emit_after + 1e-5 or end < start:
                continue
            # 양쪽60ms 문맥 + 최소160ms 증거. 아주 짧은 단어도3프레임 이상 비교 가능.
            center = (start + end) / 2
            a = max(utterance.start, min(start - .06, center - .08))
            b = min(utterance.end, max(end + .06, center + .08))
            voice_overlap = sum(max(0.0, min(b, y) - max(a, x)) for x, y in utterance.voiced_intervals)
            # Unvoiced consonants at a speech boundary may still belong to a decoded word.
            # Keep a small allowance around an already confirmed speech interval.
            boundary_gap = min((max(x - end, start - y, 0.0) for x, y in utterance.voiced_intervals),
                               default=float("inf"))
            if voice_overlap < .02 and (cfg.word_vad_context_sec <= 0
                                        or boundary_gap > cfg.word_vad_context_sec):
                rejected.append({"reason": "no_vad_support", "text": token})
                continue
            if phrase and start - phrase[-1][1] >= .35:
                rows.extend(phrase_rows(phrase, timeline, cfg, presence, logprob, lip_samples, diagnostics))
                phrase = []
            phrase.append((start, end, token, a, b))
        if phrase:
            rows.extend(phrase_rows(phrase, timeline, cfg, presence, logprob, lip_samples, diagnostics))
    return rows, rejected


def start_live(cfg):
    """노트북 셀 재실행 시 이전 세션의 worker가 남아 있으면 중복 시작하지 않습니다."""
    global _LIVE_APP
    previous = globals().get("_LIVE_APP")
    if previous is not None and previous.has_live_threads():
        raise RuntimeError("이전 세션이 아직 실행 중입니다. Q로 종료하고 완료 메시지 후 재실행하세요.")
    _LIVE_APP = LiveMultiSpeaker(cfg)
    _LIVE_APP.run()
    return _LIVE_APP

