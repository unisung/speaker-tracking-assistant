"""과제 제출 요건을 점검합니다. 표준 라이브러리만 사용합니다.

    python tools/check_submission.py

필수 항목이 하나라도 빠지면 종료 코드 1을 반환합니다. GitHub Actions에서는
저장소 공개 여부도 확인하고 결과를 실행 요약에 표로 남깁니다.
자동 점검은 항목이 있는지만 봅니다. 내용의 품질은 사람이 확인해야 합니다.
"""
import os
import re
import sys
import wave
import zipfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".venv", "speaker_env", "output", "cache", "vendor", "tmp_tts", "__pycache__", ".pytest_cache"}


def project_files():
    return [p for p in ROOT.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts)]


def slide_texts(path):
    """PPTX 슬라이드별 글자. python-pptx 없이 XML에서 직접 읽습니다."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        return [" ".join(re.findall(r"<a:t>([^<]*)</a:t>", z.read(n).decode("utf-8"))) for n in names], \
            sum(n.startswith("ppt/media/") and not n.endswith("/") for n in z.namelist())


def missing(text, topics):
    return [name for name, pattern in topics.items() if not re.search(pattern, text)]


def check_source():
    files = [p for p in project_files() if p.suffix == ".py"]
    for p in files:
        compile(p.read_text(encoding="utf-8-sig"), str(p), "exec")
    ok = (ROOT / "speaker_app" / "__main__.py").is_file()
    return ok, f"Python 파일 {len(files)}개, 문법 오류 없음"


def check_samples():
    names = ["demo_conversation.wav", "demo_asd_scores.csv", "demo_truth.csv", "demo_whisper_result.json"]
    absent = [n for n in names if not (ROOT / "samples" / n).is_file() or not (ROOT / "samples" / n).stat().st_size]
    if absent:
        return False, "없음: " + ", ".join(absent)
    with wave.open(str(ROOT / "samples" / names[0]), "rb") as w:
        seconds = w.getnframes() / w.getframerate()
    return True, f"음성 {seconds:.0f}초와 점수·정답·전사 파일"


def check_requirements():
    files = sorted(ROOT.glob("requirements*.txt"))
    return (ROOT / "requirements.txt").is_file(), ", ".join(p.name for p in files)


def check_slides():
    decks = [p for p in project_files() if p.suffix == ".pptx"]
    if not decks:
        return False, "PPTX 없음"
    slides, _ = slide_texts(decks[0])
    return 5 <= len(slides) <= 10, f"{decks[0].relative_to(ROOT).as_posix()}, {len(slides)}장"


def check_slide_topics():
    decks = [p for p in project_files() if p.suffix == ".pptx"]
    if not decks:
        return False, "PPTX 없음"
    slides, images = slide_texts(decks[0])
    absent = missing(" ".join(slides), {
        "기획 의도": r"기획", "시스템 구조": r"얼굴 추적.*화자 배정", "LLM 활용": r"프롬프트",
        "디버깅 과정": r"원인", "실행 결과": r"실행 화면|샘플 결과"})
    if not images:
        absent.append("실행 화면 이미지")
    return not absent, "빠진 내용: " + ", ".join(absent) if absent else f"필수 내용 5가지와 이미지 {images}개"


def check_readme():
    path = ROOT / "README.md"
    if not path.is_file():
        return False, "루트에 README.md 없음"
    headings = "\n".join(re.findall(r"^#{2,3} .+$", path.read_text(encoding="utf-8"), re.M))
    absent = missing(headings, {"프로젝트 개요": "개요", "주요 기능": "주요 기능", "실행 환경·구동 명령": "실행",
                                "핵심 프롬프트": "프롬프트", "문제 해결 과정": "문제 해결"})
    return not absent, "빠진 제목: " + ", ".join(absent) if absent else "필수 항목 5가지"


def check_links():
    broken = []
    for page in (p for p in project_files() if p.suffix == ".md"):
        for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:|#|\.\./\.\./", link):
                continue
            if not (page.parent / unquote(link.split("#")[0])).exists():
                broken.append(f"{page.name} → {link}")
    return not broken, "끊긴 링크: " + ", ".join(broken) if broken else "문서 안의 파일 링크 정상"


def check_private_files():
    """시험 참가자의 녹음·세션 로그와 모델 가중치가 섞여 들어가는 것을 막습니다."""
    bad = [p.relative_to(ROOT).as_posix() for p in project_files()
           if re.match(r"utterance_\d+\.wav|events\.jsonl|selected_input_check\.wav", p.name)
           or p.suffix in {".model", ".pth", ".onnx", ".pt"} or p.stat().st_size > 50 * 1024 ** 2]
    return not bad, "제외 필요: " + ", ".join(bad[:5]) if bad else "참가자 녹음·로그, 모델 가중치 없음"


CHECKS = [
    ("전체 소스 코드", check_source), ("샘플 입력 파일", check_samples), ("패키지 의존성 목록", check_requirements),
    ("발표자료 5~10장", check_slides), ("발표자료 필수 내용", check_slide_topics),
    ("루트 README 필수 항목", check_readme), ("문서 링크", check_links), ("공개하면 안 되는 파일", check_private_files),
]


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    rows = []
    for name, check in CHECKS:
        try:
            ok, detail = check()
        except Exception as exc:  # 한 항목이 실패해도 나머지를 모두 보여 줍니다.
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        rows.append(("통과" if ok else "실패", name, detail))

    private = os.getenv("REPO_PRIVATE")
    if private == "false":
        rows.append(("통과", "저장소 공개 설정", "Public"))
    elif private == "true":
        rows.append(("주의", "저장소 공개 설정", "Private입니다. Public으로 바꾸거나 king-wss를 초대하세요."))
    else:
        rows.append(("직접 확인", "저장소 공개 설정", "GitHub에 올린 뒤 확인"))
    rows.append(("직접 확인", "LMS에 URL 텍스트 파일 제출", "자동으로 확인할 수 없음"))

    for state, name, detail in rows:
        print(f"[{state}] {name}: {detail}")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("## 과제 제출 요건 점검\n\n| 결과 | 항목 | 내용 |\n|---|---|---|\n")
            f.writelines(f"| {state} | {name} | {detail.replace('|', '/')} |\n" for state, name, detail in rows)
    return int(any(state == "실패" for state, _, _ in rows))


if __name__ == "__main__":
    sys.exit(main())
