"""샘플 입력으로 실제 처리 경로를 실행하는 통합 테스트."""
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import offline_demo  # noqa: E402


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    return {**offline_demo.run(folder), "folder": folder}


def test_v5_clock_reproduces_the_field_failure(result):
    gaps, utterances = result["before"]
    assert gaps > 1000 and utterances == 0


def test_v6_clock_keeps_audio_continuous(result):
    gaps, utterances = result["after"]
    assert gaps == 0 and utterances >= 8


def test_assigned_rows_match_the_synthetic_truth(result):
    # 잘못된 사람에게 붙이는 것보다 Unknown으로 남기는 것이 이 앱의 원칙
    for row in result["rows"]:
        speaker = row["decision"].speaker_id
        if speaker is not None:
            assert speaker == offline_demo.expected_speaker(row, result["truth"])


def test_all_four_speakers_and_offscreen_voice_appear(result):
    assert {r["decision"].speaker_id for r in result["rows"]} == {1, 2, 3, 4, None}


def test_output_files(result):
    with (result["folder"] / "transcripts.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == len(result["rows"])
    assert "report.html" in {p.name for p in result["folder"].iterdir()}


def test_readme_options_exist_in_cli():
    """README의 명령이 실제 CLI와 어긋나지 않는지 확인 (--live-chunk-sec 오류 재발 방지)."""
    help_text = subprocess.run([sys.executable, "-m", "speaker_app", "--help"], cwd=ROOT,
                               capture_output=True, check=True,
                               env={**os.environ, "PYTHONUTF8": "1"}).stdout.decode("utf-8", "replace")
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("`\n", " ").replace("\\\n", " ")
    options = {o for line in readme.splitlines()
               if re.search(r"-m speaker_app|speaker-tracker:jetson --", line)
               for o in re.findall(r"(?<=\s)--[a-z][a-z-]+", re.split(r"-m speaker_app|speaker-tracker:jetson", line)[-1])}
    assert options and not [o for o in options if o not in help_text]
