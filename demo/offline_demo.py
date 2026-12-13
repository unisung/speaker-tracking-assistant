"""카메라·마이크·GPU 없이 speaker_app의 실제 처리 코드를 샘플 입력으로 실행합니다.

    python demo/offline_demo.py                    # 저장된 Whisper 결과 사용 (GPU·모델 불필요)
    python demo/offline_demo.py --whisper small    # 샘플 음성을 Whisper로 직접 전사

실제 코드로 실행되는 단계: 오디오 콜백 시계 → 16 kHz 변환 → WebRTC VAD 발화 분할
→ (선택) Whisper → 단어별 화자 배정 → 말풍선 화면 그리기.
합성으로 대신하는 입력: 음성(TTS), 얼굴 위치, 얼굴별 발화 점수(TalkNet 출력 대신 난수).
따라서 이 결과는 동작 확인용이며 화자 인식 정확도의 근거가 아닙니다.
"""
import argparse
import csv
import html
import json
import queue
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speaker_app import live  # noqa: E402

SAMPLES = ROOT / "samples"
BUFFER_SEC = 0.020      # 실제 세션과 같은 20 ms 콜백 버퍼
BUFFERS_PER_BURST = 2   # 장치가 버퍼 2개를 한꺼번에 전달하는 상황
COLORS = ("#257de0", "#f47230", "#00b894", "#6a4ce2")


class OfflineApp(live.LiveMultiSpeaker):
    """장치 입력만 파일로 바꾼 앱. legacy_clock=True이면 v5의 시계 처리를 재현합니다."""

    def __init__(self, cfg, legacy_clock=False):
        super().__init__(cfg)
        self.legacy_clock = legacy_clock
        self.session_start = 0.0
        self.audio_queue = queue.Queue()
        self.utterance_queue = queue.Queue()

    def _audio_callback(self, indata, frames, timing, status):
        if self.legacy_clock:
            # v5: ADC 시각이 없으면 버퍼마다 '현재 시각'으로 시계를 다시 맞췄습니다.
            self.callback_next_time = None
        super()._audio_callback(indata, frames, timing, status)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("16-bit mono WAV가 필요합니다.")
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def segment_audio(rate, audio, output, legacy_clock=False):
    """ADC 시각이 0이고 버퍼가 묶음으로 도착하는 장치를 흉내 내어 발화를 분할합니다."""
    import webrtcvad

    app = OfflineApp(live.LiveConfig(log_dir=str(output), silence_sec=.36), legacy_clock)
    app.input_rate = rate
    live.webrtcvad = webrtcvad
    clock = SimpleNamespace(now=0.0)
    real_time = live.time
    live.time = SimpleNamespace(perf_counter=lambda: clock.now, time=time.time)
    try:
        block = int(rate * BUFFER_SEC)
        missing_adc = SimpleNamespace(inputBufferAdcTime=0.0, currentTime=0.0)
        status = SimpleNamespace(input_overflow=False)
        count = len(audio) // block
        for i in range(count):
            # 묶음의 마지막 버퍼가 채워진 시각에 묶음 전체가 함께 도착
            clock.now = (i // BUFFERS_PER_BURST + 1) * BUFFERS_PER_BURST * BUFFER_SEC
            app._audio_callback(audio[i * block:(i + 1) * block, None], block, missing_adc, status)
        app.stop_event.set()
        app._audio_process()
    finally:
        live.time = real_time
    if not app.errors.empty():
        raise RuntimeError(app.errors.get()[1])
    utterances = []
    while not app.utterance_queue.empty():
        utterances.append(app.utterance_queue.get()[0])
    return app, utterances


def transcribe(utterances, model_name, device):
    import torch
    import whisper

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)
    results = []
    for u in utterances:
        audio = np.frombuffer(u.pcm, "<i2").astype(np.float32) / 32768
        started = time.perf_counter()
        # live.py의 --fast 실행과 같은 옵션
        r = model.transcribe(audio, language="ko", fp16=device.startswith("cuda"), beam_size=None,
                             temperature=0.0, condition_on_previous_text=False, word_timestamps=True,
                             verbose=None, no_speech_threshold=.6, logprob_threshold=-1.0,
                             compression_ratio_threshold=2.4)
        results.append({
            "start_sec": round(u.start, 3), "end_sec": round(u.end, 3),
            "asr_sec": round(time.perf_counter() - started, 3),
            "segments": [{
                "start": float(s["start"]), "end": float(s["end"]), "text": s["text"],
                "avg_logprob": float(s["avg_logprob"]), "no_speech_prob": float(s["no_speech_prob"]),
                "compression_ratio": float(s["compression_ratio"]),
                "words": [{"start": float(w["start"]), "end": float(w["end"]), "word": w["word"]}
                          for w in s.get("words", [])]} for s in r["segments"]]})
    return {"model": model_name, "device": device, "utterances": results}


def load_cached(utterances):
    cached = json.loads((SAMPLES / "demo_whisper_result.json").read_text(encoding="utf-8"))
    items = cached["utterances"]
    same = len(items) == len(utterances) and all(
        abs(a["start_sec"] - b.start) < .05 and abs(a["end_sec"] - b.end) < .05 for a, b in zip(items, utterances))
    if not same:
        raise RuntimeError("발화 구간이 저장된 Whisper 결과와 다릅니다. --whisper small로 다시 전사하세요.")
    return cached


def load_scores(timeline):
    with (SAMPLES / "demo_asd_scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    times = np.array([float(r["time_sec"]) for r in rows]) + .02  # 프레임 구간의 가운데
    scores = {i: np.array([float(r[f"person_{i}"]) for r in rows]) for i in range(1, 5)}
    timeline.add(times, scores)
    return times, scores


def expected_speaker(row, truth):
    center = (row["start"] + row["end"]) / 2
    for line in truth:
        if float(line["start_sec"]) - .2 <= center <= float(line["end_sec"]) + .2:
            return int(line["speaker"])
    return None


def draw_screen(app, times, scores, rows, path):
    """앱의 _draw()로 합성 장면 한 장을 그립니다."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    live.cv2, live.Image, live.ImageDraw = cv2, Image, ImageDraw
    app.font = None
    for name in ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                 "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
        if Path(name).is_file():
            app.font = ImageFont.truetype(name, 20)
            break
    if app.font is None:
        print("[알림] 한글 글꼴을 찾지 못해 화면 예시는 건너뜁니다.")
        return None
    frame = np.full((540, 960, 3), (92, 84, 78), np.uint8)
    boxes, identities = {}, {}
    for tid in range(1, 5):
        cx, cy = 135 + (tid - 1) * 230, 300
        cv2.ellipse(frame, (cx, cy + 150), (85, 70), 0, 180, 360, (120, 110, 100), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (48, 62), 0, 0, 360, (178, 196, 214), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx - 18, cy - 10), 5, (60, 60, 60), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx + 18, cy - 10), 5, (60, 60, 60), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy + 28), (16, 5), 0, 0, 360, (90, 90, 160), -1, cv2.LINE_AA)
        boxes[tid] = (cx - 62, cy - 75, cx + 62, cy + 75)
        identities[tid] = {"person_id": tid, "visible_since": 0.0}
    known = [r for r in rows if r["decision"].speaker_id is not None]
    row = next((r for r in known if r["decision"].speaker_id == 2), known[0])
    now = row["end"] - .1
    tid = row["decision"].speaker_id
    bubble = {"text": row["text"], "person_id": tid, "speech_start": row["start"],
              "speech_end": row["end"], "expires": now + 6}
    captions = [{**bubble, "tid": r["decision"].speaker_id, "person_id": r["decision"].speaker_id,
                 "text": r["text"], "speech_start": r["start"]} for r in rows if r["end"] <= row["end"]]
    index = int(np.argmin(np.abs(times - now)))
    app.metrics["vision_fps"] = 25.0
    image = app._draw(frame, boxes, identities, {}, {i: float(s[index]) for i, s in scores.items()},
                      now, {tid: bubble}, captions, "SYNTHETIC DEMO", now)
    ok, data = cv2.imencode(".png", image)
    path.write_bytes(data.tobytes())
    return path.name if ok else None


def write_report(path, rows, truth, duration, before, after, engine, screen):
    def lane(start, end, y, color, label):
        x, w = 60 + start / duration * 860, (end - start) / duration * 860
        return (f'<rect x="{x:.1f}" y="{y}" width="{max(w, 2):.1f}" height="18" rx="3" fill="{color}">'
                f'<title>{html.escape(label)}</title></rect>')

    marks = []
    for line in truth:
        s = int(line["speaker"])
        y = 12 + (s - 1) * 34 if s else 148
        marks.append(lane(float(line["start_sec"]), float(line["end_sec"]), y, "#d9dde3", "정답: " + line["text"]))
    for r in rows:
        s = r["decision"].speaker_id
        y = (12 + (s - 1) * 34 if s else 148) + 5
        marks.append(lane(r["start"], r["end"], y, COLORS[s - 1] if s else "#666", "출력: " + r["text"]))
    labels = "".join(f'<text x="0" y="{26 + i * 34}">{t}</text>'
                     for i, t in enumerate(["Person 1", "Person 2", "Person 3", "Person 4", "Unknown"]))
    ticks = "".join(f'<text x="{60 + t / duration * 860:.0f}" y="196" text-anchor="middle">{t}s</text>'
                    for t in range(0, int(duration) + 1, 5))
    body = "".join(
        f"<tr><td>{r['start']:.2f}–{r['end']:.2f}</td><td>{'Person %d' % r['decision'].speaker_id if r['decision'].speaker_id else 'Unknown'}</td>"
        f"<td>{html.escape(r['text'])}</td><td>{r['decision'].reason}</td>"
        f"<td>{'일치' if (r['decision'].speaker_id or 0) == expected_speaker(r, truth) else '불일치'}</td></tr>" for r in rows)
    shot = f'<h2>앱 화면 예시 (합성 얼굴)</h2><img src="{screen}" alt="합성 장면에 그린 말풍선">' if screen else ""
    path.write_text(f"""<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><title>화자 인식 오프라인 데모</title>
<style>body{{font:15px/1.6 "Malgun Gothic",sans-serif;max-width:980px;margin:32px auto;padding:0 16px;color:#191919}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}}
svg text{{font-size:12px;fill:#555}}img{{max-width:100%}}.note{{background:#f3f5f8;padding:12px 16px;border-radius:8px}}
h2{{margin-top:32px;font-size:19px}}</style>
<h1>화자 인식 오프라인 데모</h1>
<p class="note">음성은 TTS, 얼굴별 발화 점수는 난수로 만든 합성 입력입니다. 발화 분할과 화자 배정은 <code>speaker_app</code>의
실제 코드로 실행했습니다. 화자 인식 정확도를 나타내는 결과가 아닙니다. 전사: {html.escape(engine)}</p>
<h2>누가 언제 말했나</h2><svg viewBox="0 0 930 200" role="img" aria-label="화자별 타임라인">{''.join(marks)}{labels}{ticks}</svg>
<p>회색은 샘플의 정답 구간, 색 막대는 프로그램 출력입니다.</p>
<h2>전사와 화자 배정</h2><table><tr><th>시간(초)</th><th>화자</th><th>내용</th><th>판정 사유</th><th>샘플 정답과 비교</th></tr>{body}</table>
{shot}
<h2>오디오 시계 수정 전후 (같은 샘플)</h2>
<table><tr><th></th><th>오디오 불연속</th><th>검출된 발화</th></tr>
<tr><td>v5 방식: 버퍼마다 시계 재설정</td><td>{before[0]}</td><td>{before[1]}</td></tr>
<tr><td>v6: 샘플 수로 시계 진행</td><td>{after[0]}</td><td>{after[1]}</td></tr></table></html>""", encoding="utf-8")


def run(output, whisper_model=None, device="auto", save_cache=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rate, audio = read_wav(SAMPLES / "demo_conversation.wav")
    with (SAMPLES / "demo_truth.csv").open(encoding="utf-8") as f:
        truth = list(csv.DictReader(f))

    old_app, old_utterances = segment_audio(rate, audio, output / "sessions_v5_clock", legacy_clock=True)
    app, utterances = segment_audio(rate, audio, output / "sessions")
    before = (old_app.metrics["audio_gap"], len(old_utterances))
    after = (app.metrics["audio_gap"], len(utterances))

    if whisper_model:
        result = transcribe(utterances, whisper_model, device)
        engine = f"Whisper {result['model']} ({result['device']}, 이번에 실행)"
        if save_cache:
            (SAMPLES / "demo_whisper_result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        result = load_cached(utterances)
        engine = f"Whisper {result['model']} (미리 실행해 저장한 결과)"

    times, scores = load_scores(app.score_history)
    rows = []
    for utterance, item in zip(utterances, result["utterances"]):
        accepted, _ = live.attribute_result(item, utterance, app.score_history, app.cfg)
        rows.extend(accepted)

    with (output / "transcripts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["start_sec", "end_sec", "speaker", "text", "reason", "expected_speaker"])
        for r in rows:
            speaker, expected = r["decision"].speaker_id, expected_speaker(r, truth)
            writer.writerow([f"{r['start']:.3f}", f"{r['end']:.3f}", f"Person {speaker}" if speaker else "Unknown",
                             r["text"], r["decision"].reason, f"Person {expected}" if expected else "Unknown"])
    screen = draw_screen(app, times, scores, rows, output / "screen_synthetic.png")
    write_report(output / "report.html", rows, truth, len(audio) / rate, before, after, engine, screen)
    return {"rows": rows, "truth": truth, "before": before, "after": after, "engine": engine}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="output/demo")
    parser.add_argument("--whisper", metavar="MODEL", help="tiny/base/small 등. 생략하면 저장된 결과 사용")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save-cache", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    result = run(args.output, args.whisper, args.device, args.save_cache)
    print(f"전사: {result['engine']}")
    for r in result["rows"]:
        speaker = r["decision"].speaker_id
        print(f"[{r['start']:6.2f}–{r['end']:6.2f}s] {f'Person {speaker}' if speaker else 'Unknown ':8} {r['text']}  ({r['decision'].reason})")
    match = sum((r["decision"].speaker_id or 0) == expected_speaker(r, result["truth"]) for r in result["rows"])
    print(f"\n합성 정답과 일치: {match}/{len(result['rows'])}행 (동작 확인용, 정확도 아님)")
    print(f"시계 수정 전(v5): 불연속 {result['before'][0]}회, 발화 {result['before'][1]}개")
    print(f"시계 수정 후(v6): 불연속 {result['after'][0]}회, 발화 {result['after'][1]}개")
    print(f"보고서: {Path(args.output) / 'report.html'}")


if __name__ == "__main__":
    main()
