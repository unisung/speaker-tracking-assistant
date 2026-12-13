"""합성 문장 WAV를 이어 붙여 samples/의 데모 입력을 만듭니다.

1) powershell -ExecutionPolicy Bypass -File tools/make_sample_audio.ps1 -OutDir tmp_tts
2) python tools/build_sample.py tmp_tts

생성물
- demo_conversation.wav : TTS 문장 + 무음 + 약한 잡음 (44.1 kHz mono)
- demo_truth.csv        : 문장별 시작·종료 시각과 정답 화자 (0 = 화면 밖 화자)
- demo_asd_scores.csv   : 25 fps 얼굴별 발화 점수. TalkNet 출력이 아니라 난수로 만든 합성값
"""
import csv
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RATE, FPS = 44100, 25
GAP_SEC = 0.9
SPEAKERS = 4


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64)


def trim(x, threshold=150):
    loud = np.flatnonzero(np.abs(x) > threshold)
    return x[loud[0]:loud[-1] + 1]


def main(folder):
    samples = ROOT / "samples"
    rng = np.random.default_rng(20261213)
    with (samples / "demo_script.csv").open(encoding="utf-8") as f:
        script = list(csv.DictReader(f))
    parts, truth, cursor = [np.zeros(int(RATE * 1.0))], [], 1.0
    for line in script:
        x = trim(read_wav(Path(folder) / f"line_{line['line']}.wav")) * 0.6
        truth.append({**line, "start_sec": round(cursor, 3), "end_sec": round(cursor + len(x) / RATE, 3)})
        gap = np.zeros(int(RATE * GAP_SEC))
        parts += [x, gap]
        cursor += (len(x) + len(gap)) / RATE
    audio = np.concatenate(parts)
    audio += rng.normal(0, 12, len(audio))
    with wave.open(str(samples / "demo_conversation.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(audio, -32768, 32767).astype("<i2").tobytes())

    with (samples / "demo_truth.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["line", "speaker", "start_sec", "end_sec", "text"])
        writer.writeheader()
        writer.writerows(truth)

    times = np.arange(0, len(audio) / RATE, 1 / FPS)
    scores = rng.normal(-2.0, 0.5, (SPEAKERS, len(times)))  # 말하지 않는 얼굴은 음수 로짓
    for line in truth:
        if line["speaker"] == "0":
            continue  # 화면 밖 화자: 네 얼굴 모두 음수 유지 → Unknown이 정답
        mask = (times >= line["start_sec"] - .04) & (times <= line["end_sec"] + .04)
        scores[int(line["speaker"]) - 1, mask] = rng.normal(2.5, 0.6, mask.sum())
    with (samples / "demo_asd_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_sec"] + [f"person_{i + 1}" for i in range(SPEAKERS)])
        writer.writerows([f"{t:.2f}"] + [f"{v:.3f}" for v in row] for t, row in zip(times, scores.T))
    print(f"{len(audio) / RATE:.1f}초, 문장 {len(truth)}개, 점수 {len(times)}프레임")


if __name__ == "__main__":
    main(sys.argv[1])
