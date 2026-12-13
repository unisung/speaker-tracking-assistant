"""Read-only analysis of speaker_app session logs using the standard library.

Usage: python analyze_session.py SESSION_OR_OUTPUT_DIRECTORY [--json]

An output directory is searched one level down.  The complete child session
whose events.jsonl was modified most recently is selected; the chosen path and
selection rule are always reported.  No audio text, files, or network requests
are emitted or changed by the analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


REQUIRED_FILES = ("config.json", "events.jsonl", "transcripts.csv")
TRACK_EVENTS = {"track_started", "track_returned", "track_missing"}


class AnalysisError(ValueError):
    """An input problem that can be reported without a Python traceback."""


def _complete_directory(path):
    return path.is_dir() and all((path / name).is_file() for name in REQUIRED_FILES)


def select_session(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise AnalysisError(f"폴더를 찾을 수 없습니다: {path}")
    if _complete_directory(path):
        return path, "provided_session", 1
    candidates = [child for child in path.iterdir() if _complete_directory(child)]
    if not candidates:
        names = ", ".join(REQUIRED_FILES)
        raise AnalysisError(f"{path}: {names}이 모두 있는 세션을 찾지 못했습니다. 직속 하위 폴더까지 확인했습니다.")
    chosen = max(candidates, key=lambda item: ((item / "events.jsonl").stat().st_mtime_ns, item.name))
    return chosen.resolve(), "latest_events_file_mtime", len(candidates)


def _number(value, location):
    if isinstance(value, bool):
        raise AnalysisError(f"{location}: 유한한 숫자가 필요합니다.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnalysisError(f"{location}: 유한한 숫자가 필요합니다.") from exc
    if not math.isfinite(result):
        raise AnalysisError(f"{location}: 유한한 숫자가 필요합니다.")
    return result


def _reject_json_constant(value):
    raise ValueError(f"JSON에서 허용하지 않는 상수: {value}")


def _read_config(path):
    try:
        with path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"{path}: JSON 오류, 행 {exc.lineno}, 열 {exc.colno}: {exc.msg}") from exc
    except ValueError as exc:
        raise AnalysisError(f"{path}: JSON 오류: {exc}") from exc
    if not isinstance(data, dict):
        raise AnalysisError(f"{path}: 최상위 JSON 값은 객체여야 합니다.")
    return data


def _read_events(path):
    events = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, text in enumerate(handle, 1):
            if not text.strip():
                continue
            try:
                event = json.loads(text, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise AnalysisError(f"{path}: JSONL 오류, 행 {line_number}, 열 {exc.colno}: {exc.msg}") from exc
            except ValueError as exc:
                raise AnalysisError(f"{path}: JSONL 오류, 행 {line_number}: {exc}") from exc
            location = f"{path}: 행 {line_number}"
            if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                raise AnalysisError(f"{location}: 문자열 event 필드가 있는 JSON 객체가 필요합니다.")
            if "session_sec" in event:
                event["session_sec"] = _number(event["session_sec"], f"{location} session_sec")
            if event["event"] in TRACK_EVENTS:
                # Do not silently substitute write time for observation time.
                if "observed_sec" not in event:
                    raise AnalysisError(f"{location}: 가시 구간 복원에 필요한 observed_sec가 없습니다.")
                event["observed_sec"] = _number(event["observed_sec"], f"{location} observed_sec")
                tid = event.get("track_id")
                if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                    raise AnalysisError(f"{location}: track_id는 0 이상의 정수여야 합니다.")
            events.append(event)
    return events


def _read_transcripts(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        needed = {"start_sec", "end_sec", "reason"}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            raise AnalysisError(f"{path}: CSV에 start_sec, end_sec, reason 열이 필요합니다.")
        try:
            for row in reader:
                location = f"{path}: 행 {reader.line_num}"
                if None in row:
                    raise AnalysisError(f"{location}: 헤더보다 열이 많습니다. CSV 인용부호를 확인하세요.")
                start = _number(row.get("start_sec"), f"{location} start_sec")
                end = _number(row.get("end_sec"), f"{location} end_sec")
                if end < start:
                    raise AnalysisError(f"{location}: end_sec가 start_sec보다 작습니다.")
                # Discard spoken text, paths, and unnecessary personal content.
                rows.append({"start_sec": start, "end_sec": end,
                             "reason": row.get("reason") or "not_recorded",
                             "identity_status": row.get("identity_status") or "not_recorded"})
        except csv.Error as exc:
            raise AnalysisError(f"{path}: CSV 오류, 행 {reader.line_num}: {exc}") from exc
    return rows


def reconstruct_visibility(events, horizon):
    """Return half-open intervals with observed track counts, never person IDs."""
    changes = sorted((event for event in events if event["event"] in TRACK_EVENTS),
                     key=lambda event: event["observed_sec"])
    intervals, warnings = [], []
    active = set()
    previous = min(0.0, changes[0]["observed_sec"]) if changes else 0.0
    for event in changes:
        at, tid = event["observed_sec"], event["track_id"]
        if at > previous:
            intervals.append((previous, at, len(active)))
        if event["event"] == "track_missing":
            if tid not in active:
                warnings.append(f"track {tid}: 활성 시작 기록 없이 track_missing이 관측되었습니다.")
            active.discard(tid)
        else:
            if tid in active:
                warnings.append(f"track {tid}: 활성 상태에서 시작 또는 재등장 기록이 중복되었습니다.")
            active.add(tid)
        previous = at
    if horizon > previous:
        intervals.append((previous, horizon, len(active)))
    return intervals, len(changes), sorted(active), list(dict.fromkeys(warnings))


def _counts(rows):
    return {"rows": len(rows),
            "reason_counts": dict(sorted(Counter(row["reason"] for row in rows).items())),
            "identity_status_counts": dict(sorted(Counter(row["identity_status"] for row in rows).items()))}


def _overlaps(row, intervals, minimum_tracks):
    return any(count >= minimum_tracks and max(start, row["start_sec"]) < min(end, row["end_sec"])
               for start, end, count in intervals)


def analyze_session(path):
    directory, selection, candidate_count = select_session(path)
    config = _read_config(directory / "config.json")
    events = _read_events(directory / "events.jsonl")
    rows = _read_transcripts(directory / "transcripts.csv")
    logged_times = [event["session_sec"] for event in events if "session_sec" in event]
    observation_times = [event["observed_sec"] for event in events if event["event"] in TRACK_EVENTS]
    horizon = max([0.0, *logged_times, *observation_times, *(row["end_sec"] for row in rows)])
    intervals, track_event_count, open_tracks, warnings = reconstruct_visibility(events, horizon)
    visibility_valid = bool(track_event_count) and not warnings
    visible, no_visible, four_visible, zero_length = [], [], [], []
    unclassified = []
    for row in rows:
        if row["end_sec"] == row["start_sec"]:
            zero_length.append(row)
        elif not visibility_valid:
            unclassified.append(row)
        elif _overlaps(row, intervals, 1):
            visible.append(row)
            if _overlaps(row, intervals, 4):
                four_visible.append(row)
        else:
            no_visible.append(row)
    session_end = [event for event in events if event["event"] == "session_end"]
    if not session_end:
        warnings.append("session_end가 없어 기록 완결 여부를 확인할 수 없습니다. 중간 스냅샷일 수 있습니다.")
    if not track_event_count:
        warnings.append("track 가시성 이벤트가 없어 화면 내외 분리를 하지 않았습니다.")
    if zero_length:
        warnings.append("길이 0인 전사 행은 양의 길이 겹침을 판정할 수 없어 별도로 집계했습니다.")
    if open_tracks:
        warnings.append("미종료 track의 마지막 관측 상태를 분석 범위 끝까지 유지해 계산했습니다.")
    diagnostics = [event for event in events if event["event"] == "diagnostics"]
    final_counters = session_end[-1] if session_end else (diagnostics[-1] if diagnostics else {})
    counter_names = ("audio_overflow", "audio_queue_drop", "clock_fallback", "audio_gap",
                     "video_queue_drop", "asr_skipped", "incomplete_candidate_bins")
    capture_events = [event for event in events if event["event"] == "capture_start"]
    capture_epoch = capture_events[0].get("wall_epoch") if capture_events else None
    config_epoch = config.get("session_wall_epoch")
    epoch_difference = None
    if capture_epoch is not None and config_epoch is not None:
        epoch_difference = _number(capture_epoch, "capture_start.wall_epoch") - _number(config_epoch, "config.session_wall_epoch")
        if abs(epoch_difference) > .001:
            warnings.append("config와 capture_start의 기준 시각이 다릅니다. 외부 기록과 대조할 때 capture_start.wall_epoch를 사용하세요.")
    wanted_config = ("video_device", "audio_device", "audio_device_name", "audio_channel",
                     "audio_channels", "audio_sample_rate", "actual_rate", "audio_video_offset_sec",
                     "asd_model", "whisper_model", "device", "whisper_device",
                     "reid", "reid_enabled", "reid_dir")
    return {
        "schema_version": 1,
        "selected_session": {"path": str(directory), "selection_method": selection,
                             "candidate_count": candidate_count},
        "config": {key: config.get(key) for key in wanted_config},
        "recording": {"session_end_recorded": bool(session_end),
                      "completion_status": "session_end_recorded" if session_end else "completion_unconfirmed",
                      "last_logged_session_sec": max(logged_times) if logged_times else None,
                      "analysis_horizon_sec": horizon,
                      "capture_wall_epoch": capture_epoch,
                      "config_wall_epoch": config_epoch,
                      "capture_minus_config_epoch_sec": epoch_difference},
        "transcripts": {**_counts(rows), "matched_rows": sum(row["reason"] == "matched" for row in rows),
                        "visible_overlap": _counts(visible), "no_visible_overlap": _counts(no_visible),
                        "four_track_overlap": _counts(four_visible), "zero_duration": _counts(zero_length),
                        "visibility_unclassified": _counts(unclassified)},
        "visibility": {"track_event_count": track_event_count, "interval_count": len(intervals),
                       "status": "reconstructed" if visibility_valid else "unavailable_or_inconsistent",
                       "open_tracks_at_end": open_tracks,
                       "overlap_rule": "positive-duration overlap of half-open [start_sec, end_sec) intervals",
                       "four_track_overlap_is_subset_of_visible_overlap": True},
        "diagnostics": {key: final_counters.get(key) for key in counter_names},
        "notes": [
            "matched는 프로그램이 화자를 선택했다는 뜻입니다. 실제 발화자 정답률이나 인식 정확도가 아닙니다.",
            "가시 구간은 observed_sec 기반의 검출 track 이벤트로 복원합니다. 실제 인물 또는 실제 발화의 정답이 아닙니다.",
            "가시 구간과 일부라도 겹친 행을 집계합니다. 해당 문장 전체에서 얼굴이 보였다는 뜻은 아닙니다.",
            "4개 이상 track 겹침 행은 가시 구간 겹침 행의 부분집합이며, 별도 합산하면 중복됩니다.",
            "no_visible_overlap은 로그상 양의 길이 겹침이 없다는 뜻이며, 음성의 실제 화자가 화면 밖이었다는 판정은 아닙니다.",
            "incomplete_candidate_bins는 중첩 ASD 창에서 같은 bin을 반복 집계할 수 있어 고유 프레임 수나 결측 시간으로 환산할 수 없습니다.",
            "device와 whisper_device는 요청 설정입니다. auto만으로 실제 GPU 실행을 확정할 수 없습니다.",
            "분위수와 인식률은 계산하지 않았습니다. 음성 원문은 출력하지 않습니다.",
        ],
        "warnings": warnings,
    }


def _format_counts(counts):
    return ", ".join(f"{key}={value}" for key, value in counts.items()) or "없음"


def format_report(report):
    selected, config, recording, rows = (report[key] for key in ("selected_session", "config", "recording", "transcripts"))
    show = lambda value: "미기록" if value is None else str(value)
    selection = "지정한 세션" if selected["selection_method"] == "provided_session" else "직속 하위의 완비 세션 중 events.jsonl 수정 시각이 가장 최신인 세션"
    lines = [f"선택한 세션: {selected['path']}", f"선택 기준: {selection}",
             f"기록 상태: {'session_end 기록 있음' if recording['session_end_recorded'] else '기록 완결 미확인 (session_end 없음)'}",
             f"마지막 로그 상대 시각: {show(recording['last_logged_session_sec'])}초", "",
             "설정", f"  카메라 인덱스: {show(config['video_device'])}",
             f"  마이크: {show(config['audio_device_name'])} / 인덱스 {show(config['audio_device'])} / 채널 {show(config['audio_channel'])}",
             f"  실제 입력률: {show(config['actual_rate'])} Hz / 요청 입력률: {show(config['audio_sample_rate'])}",
             f"  오디오 시각 offset: {show(config['audio_video_offset_sec'])}초 (양수는 오디오 시각을 뒤로 이동)",
             f"  ASD: {show(config['asd_model'])} / Whisper: {show(config['whisper_model'])}",
             f"  요청 실행 장치: ASD {show(config['device'])}, Whisper {show(config['whisper_device'])}",
             f"  ReID: {show(config['reid'])} / 활성 기록: {show(config['reid_enabled'])} / 모델 경로: {show(config['reid_dir'])}", "",
             f"전사 총 {rows['rows']}행", f"  reason: {_format_counts(rows['reason_counts'])}",
             f"  identity_status: {_format_counts(rows['identity_status_counts'])}",
             f"  matched 판정: {rows['matched_rows']}행 (실제 정답률 아님)", "", "가시 구간과 전사 행의 겹침"]
    for key, label in (("visible_overlap", "검출 track 1개 이상과 일부 겹침"),
                       ("no_visible_overlap", "검출 가시 구간과 겹침 없음"),
                       ("four_track_overlap", "검출 track 4개 이상과 일부 겹침 (부분집합)"),
                       ("zero_duration", "길이 0으로 별도 집계"),
                       ("visibility_unclassified", "가시성 근거 부족 또는 불일치로 분류 보류")):
        group = rows[key]
        lines.append(f"  {label}: {group['rows']}행 / {_format_counts(group['reason_counts'])}")
    lines.extend(["", "최종 기록 카운터", *[f"  {key}: {show(value)}" for key, value in report["diagnostics"].items()], "", "해석 기준"])
    lines.extend(f"  - {note}" for note in report["notes"])
    if report["warnings"]:
        lines.extend(["", "확인 사항", *[f"  - {warning}" for warning in report["warnings"]]])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="speaker_app 세션 로그를 수정 없이 분석합니다. 음성 원문은 출력하지 않습니다.")
    parser.add_argument("path", help="세션 폴더 또는 세션들을 담은 output 폴더")
    parser.add_argument("--json", action="store_true", help="기계 판독용 JSON 출력 (오류 JSON은 stderr, 종료 코드 2)")
    args = parser.parse_args(argv)
    try:
        report = analyze_session(args.path)
    except (AnalysisError, OSError, UnicodeError) as exc:
        message = str(exc)
        print(json.dumps({"error": message}, ensure_ascii=False) if args.json else f"분석 실패: {message}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
