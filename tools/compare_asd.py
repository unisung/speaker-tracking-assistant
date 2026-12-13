"""Summarize the latest session of each live ASD comparison run."""
import argparse
import csv
import json
from math import ceil
import statistics
from pathlib import Path


def latest_session(path):
    if (path / "config.json").is_file():
        return path
    sessions = sorted(p.parent for p in path.glob("*/config.json"))
    if not sessions:
        raise ValueError(f"{path}: 비교할 실행 세션이 없습니다.")
    return sessions[-1]


def quantiles(values):
    if not values:
        return "—"
    ordered = sorted(values)
    p95 = ordered[ceil(.95 * len(ordered)) - 1]
    return f"{statistics.median(ordered):.2f} / {p95:.2f}"



def read_run(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with (folder / "transcripts.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    if not any(e["event"] == "session_end" for e in events):
        raise ValueError(f"{folder}: Q로 프로그램을 종료한 뒤 다시 비교하세요.")
    shown = [e["latency_sec"] for e in events if e["event"] == "bubble_display"]
    asd_time = [e["duration_ms"] for e in events if e["event"] == "asd_inference"]
    fps = [e["vision_fps"] for e in events if e["event"] == "diagnostics" and e["vision_fps"] > 0]
    unknown = sum(r["speaker"] == "Unknown" for r in rows)
    return config, [
        str(len(rows)), f"{unknown}/{len(rows)} ({unknown/len(rows):.1%})" if rows else "—",
        str(len(shown)), quantiles(shown), quantiles(asd_time),
        f"{statistics.median(fps):.1f}" if fps else "—",
        quantiles([float(r["latency_sec"]) for r in rows]),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("light", type=Path, nargs="?", default=Path("output/light-asd"))
    parser.add_argument("talk", type=Path, nargs="?", default=Path("output/talknet"))
    args = parser.parse_args()
    try:
        paths = [latest_session(args.light), latest_session(args.talk)]
        (left_config, left), (right_config, right) = [read_run(path) for path in paths]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if [left_config.get("asd_model"), right_config.get("asd_model")] != ["light-asd", "talknet"]:
        parser.error("Light-ASD 세션과 TalkNet 세션을 순서대로 지정하세요.")

    keys = ("video_device", "video_width", "video_height", "audio_device", "audio_device_name",
            "audio_channel", "actual_rate", "whisper_model", "device", "beam_size", "detection_scales",
            "asd_window_sec", "asd_interval_sec", "asd_min_score", "asd_min_margin",
            "silence_sec", "assume_single_speaker", "audio_video_offset_sec")
    differences = [key for key in keys if left_config.get(key) != right_config.get(key)]
    if differences:
        print("실행 설정 차이:", ", ".join(differences))
    for path in paths:
        print(path)
    labels = ["전사 행 수", "화자 미배정 행", "얼굴 위 말풍선 갱신 수",
              "말풍선 표시 요청 지연 P50/P95 (초)", "ASD 처리 P50/P95 (ms)",
              "얼굴 처리 FPS 중앙값", "전사 발행 지연 P50/P95 (초)"]
    print("| 지표 | Light-ASD | TalkNet |\n|---|---:|---:|")
    for label, a, b in zip(labels, left, right):
        print(f"| {label} | {a} | {b} |")


if __name__ == "__main__":
    main()
