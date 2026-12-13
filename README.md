# 청각장애 훈련생을 위한 엣지 화자 인식 자막

[![제출 점검](https://github.com/unisung/speaker-tracking-assistant/actions/workflows/check.yml/badge.svg)](https://github.com/unisung/speaker-tracking-assistant/actions/workflows/check.yml)

카메라 한 대와 마이크 한 개로 **누가 말하는지**와 **무슨 말을 했는지**를 함께 보여 주는 프로그램입니다. 말한 사람의 얼굴 옆에 한국어 자막이 말풍선으로 나타납니다.

PC에서 개발하고 **Jetson Orin Nano 8GB**에 배포하는 것을 목표로 하며, 최대 4인의 대화를 대상으로 시험합니다.

![합성 장면에 그린 앱 화면](docs/images/screen_synthetic.png)

*샘플 데모가 만든 화면입니다. 얼굴은 그림이고, 상자·말풍선·하단 자막은 실제 앱의 그리기 코드가 출력했습니다.*

- 발표자료: [PPTX](docs/presentation.pptx), [PDF](docs/presentation.pdf)
- 바로 실행해 보기: [3. 샘플로 바로 테스트](#3-샘플로-바로-테스트)

## 1. 프로젝트 개요

**배경.** 한국장애인고용공단 직업능력개발원에는 소리를 듣기 어려운 훈련생이 있습니다. 수업과 토론에서 여러 사람이 말하면 자막만으로는 누구의 말인지 알기 어렵습니다. 이 훈련생들의 학습 능률을 높이기 위해 기획했습니다.

**기존 방식과의 차이.** 기존에 쓰이는 '티키타'는 교실의 소리를 클라우드 서버로 보내고 자막을 돌려받습니다. 이 프로젝트는 웹캠, 스피커, 모니터를 Jetson에 직접 연결하고 교실 안에서 처리합니다.

```mermaid
flowchart LR
  subgraph A[기존 티키타]
    direction LR
    S1((스피커)) -- 음성 --> CLOUD[클라우드 서버]
    S2((스피커)) -- 음성 --> CLOUD
    CLOUD -- 자막 --> TV[티키타 화면]
  end
  subgraph B[이 프로젝트]
    direction LR
    W((웹캠)) --> J[Jetson<br/>얼굴·음성 처리]
    S3((스피커)) --> J
    J --> M[모니터]
  end
```

| | 기존 티키타 | 이 프로젝트 |
|---|---|---|
| 처리 위치 | 클라우드 서버 | 교실 안의 Jetson(개발은 PC) |
| 사용 중 인터넷 | 필요 | 불필요(모델을 처음 받을 때만 필요) |
| 수업 음성 | 클라우드로 전송 | 장치 밖으로 보내지 않음 |

그림의 '스피커'는 말소리를 받는 음성 입력 장치(마이크)입니다.

**화자 인식의 범위.** 화면의 `Person 1`~`Person 4`는 실행 중에 붙는 번호입니다. 이름이나 신원을 알아내지 않습니다.

## 2. 주요 기능과 구조

```mermaid
flowchart LR
  CAM[카메라] --> FACE[얼굴 검출·추적<br/>S3FD] --> REID[같은 사람 재연결<br/>YuNet·SFace]
  MIC[마이크] --> CLOCK[샘플 시계·16 kHz 변환] --> VAD[발화 구간 분할<br/>WebRTC VAD]
  FACE --> ASD[얼굴별 발화 점수<br/>TalkNet / Light-ASD]
  CLOCK --> ASD
  VAD --> STT[한국어 전사<br/>Whisper]
  ASD --> MATCH[단어 시각으로<br/>화자 배정]
  STT --> MATCH
  REID --> OUT
  MATCH --> OUT[말풍선·하단 자막<br/>CSV·이벤트 로그]
```

| 기능 | 설명 | 코드 |
|---|---|---|
| 최대 4인 얼굴 추적 | 움직여도 번호를 유지하고, 화면을 나갔다 돌아온 사람을 다시 연결 | `core.py`, `identity.py`, `face_reid.py` |
| 발화자 판정 | 입 모양과 소리를 함께 보고 얼굴마다 점수 계산 | `asd_models.py`, `light_asd.py` |
| 한국어 자막 | 단어별 시각이 있는 전사 | `live.py` |
| 화자 배정 | 발화 당시의 점수로 배정하고 근거가 부족하면 `Unknown`으로 표시 | `attribution.py`, `evidence_wait.py` |
| 기록과 진단 | 전사 CSV, 단계별 지연, 판정 사유 저장 | `caption_diagnostics.py`, `tools/analyze_session.py` |

틀린 사람에게 말풍선을 붙이면 훈련생이 내용을 잘못 이해할 수 있습니다. 그래서 확실하지 않으면 추측하지 않고 하단에 "화자 미확인"으로 표시합니다.

## 3. 샘플로 바로 테스트

카메라, 마이크, GPU가 없어도 됩니다. Python 3.10 이상이 필요합니다.

```powershell
git clone https://github.com/unisung/speaker-tracking-assistant.git
cd speaker-tracking-assistant
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe demo/offline_demo.py
.\.venv\Scripts\python.exe -m pytest -q
```

Linux와 macOS에서는 `.venv/bin/python`을 사용합니다. 실행 후 `output/demo/report.html`을 브라우저로 열면 화자별 타임라인과 전사 결과가 나옵니다.

![샘플 실행 보고서](docs/images/demo_report.png)

| 샘플 파일 | 내용 |
|---|---|
| `samples/demo_conversation.wav` | TTS로 만든 4인 대화와 화면 밖 목소리 1개(34초) |
| `samples/demo_asd_scores.csv` | 얼굴 4개의 발화 점수. TalkNet 출력이 아닌 난수 기반 합성값 |
| `samples/demo_whisper_result.json` | 위 음성을 Whisper small로 실제 전사해 저장한 결과 |
| `samples/demo_truth.csv` | 문장별 시각과 정답 화자 |

**데모가 확인하는 것:** 오디오 시계, 발화 분할, 화자 배정, 화면 그리기는 실제 앱 코드로 실행됩니다.
**확인하지 못하는 것:** 카메라 얼굴 검출과 TalkNet 추론은 포함되지 않으므로 화자 인식 정확도를 나타내지 않습니다.

전사까지 직접 실행하려면 4장의 환경에서 `python demo/offline_demo.py --whisper small`을 사용합니다.

### GitHub Actions 자동 점검

저장소에 올릴 때마다 [check.yml](.github/workflows/check.yml)이 다음을 실행합니다. Actions 탭의 **Run workflow**로 직접 실행할 수도 있습니다.

| 작업 | 내용 |
|---|---|
| 과제 요건 점검 | 소스, 샘플, 의존성, 발표자료(5~10장), README 필수 항목, 저장소 공개 여부, 참가자 녹음이 섞이지 않았는지 확인 |
| 샘플 실행 | Ubuntu와 Windows에서 설치, 자동 테스트, 4인 대화 데모 실행 |

실행 결과의 **Artifacts**에서 `demo-report`를 내려받으면 설치 없이 보고서를 볼 수 있습니다. GitHub 서버에는 카메라와 GPU가 없으므로 실시간 실행과 TalkNet 추론은 점검하지 않습니다. 같은 요건 점검을 PC에서 하려면 `python tools/check_submission.py`를 실행합니다.

## 4. Windows PC에서 실행

Windows 10/11, Python 3.10 x64, Git, NVIDIA GPU를 사용합니다. 개발 PC는 i7 데스크탑이고 GPU는 RTX 4060입니다.

```powershell
py -3.10 -m venv speaker_env
$py = ".\speaker_env\Scripts\python.exe"
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements-pc.txt

# 모델 준비(처음 한 번, 인터넷 필요)
& $py setup_asd.py
& $py setup_talknet.py
& $py setup_reid_models.py
& $py -m speaker_app --check-models --device cuda --whisper-model small --asd-model talknet

# 장치 번호 확인
& $py -m speaker_app --list-audio
& $py -m speaker_app --check-camera --camera 0
& $py -m speaker_app --check-audio --audio-device 1

# 실행(번호는 위에서 확인한 값으로 변경, 종료는 Q)
& $py -m speaker_app --camera 0 --audio-device 1 --device cuda --whisper-model small --asd-model talknet --fast --reid on
```

결과는 `output/<세션>/`에 저장됩니다. 음성은 `--save-audio`를 붙일 때만 저장합니다. 세션 요약은 `python tools/analyze_session.py output`으로 봅니다. 자세한 설정과 문제 해결은 [docs/SETUP_DETAILS.md](docs/SETUP_DETAILS.md)에 있습니다.

## 5. Jetson Orin Nano 8GB 배포

JetPack 6.2와 NVIDIA 컨테이너 런타임 기준입니다. PC에서 준비한 `vendor/Light-ASD`를 함께 복사합니다. 메모리 8GB를 CPU와 GPU가 나눠 쓰므로 Whisper는 `base`, 발화 판정은 Light-ASD로 시작합니다.

```bash
docker build -t speaker-tracker:jetson .
mkdir -p output cache
docker run --rm --runtime=nvidia --device /dev/snd speaker-tracker:jetson --list-audio
docker run --rm -it --stop-timeout 40 --runtime=nvidia \
  --device /dev/video0:/dev/video0 --device /dev/snd \
  -v "$PWD/output:/app/output" -v "$PWD/cache:/cache" \
  speaker-tracker:jetson --headless --camera 0 --audio-device 2 --device cuda --whisper-model base
```

기본 이미지는 화면 없이 터미널과 CSV로 자막을 출력합니다. 이 저장소에 있는 측정값은 모두 PC에서 얻은 것이며, Jetson의 지연·메모리 측정값은 아직 없습니다.

## 6. 시험 결과 (PC)

12월 3일부터 11일까지 PC에서 **31회, 202분** 동안 대화를 시험해 발화 3,345건을 검출하고 2,260행을 전사했습니다. 참가자의 음성과 발언은 공개하지 않습니다. 세션별 표는 [docs/field_sessions.csv](docs/field_sessions.csv)에 있습니다.

| 단계 | 시험 | 시간 | 발화 | 전사 | 화자 배정 |
|---|---|---|---|---|---|
| 12/3~12/4 모델 비교 | 15회 | 94분 | 1,465건 | 935행 | 359행 |
| 12/7 화자 배정 개선 | 4회 | 40분 | 781건 | 396행 | 114행 |
| 12/7~12/8 v3 | 4회 | 20분 | 342건 | 228행 | 94행 |
| 12/8~12/10 v5 | 3회 | 18분 | 219건 | 149행 | 73행 |
| 12/10~12/11 v6 | 5회 | 30분 | 538건 | 552행 | 281행 |

단계마다 대화와 조건이 달라 버전 간 성능 비교는 아닙니다.

### v6 주요 세션의 화자별 전사 행 수

| 세션 | P1 | P2 | P3 | P4 | 확인 중 | 미확인 |
|---|---|---|---|---|---|---|
| 12-10 13:38 | 30 | 17 | 17 | – | 1 | 32 |
| 12-10 15:21 | 23 | 9 | 8 | 15 | 0 | 46 |
| 12-11 14:31 | 17 | 11 | 10 | 8 | 9 | 46 |
| 12-11 14:38 | 16 | 22 | 23 | 33 | 9 | 147 |

번호는 세션마다 새로 붙습니다. '확인 중'은 화자는 정했지만 인물 번호가 확정되기 전의 행입니다. 미확인 271행의 이유는 발화 점수 낮음 175, 근거 부족 41, 판정 엇갈림 39, 화자 전환 9, 점수 차 작음 6, 기타 1입니다.

### v6 주요 세션의 지연

| 세션 | 길이 | 전사 | 화자 배정 | 지연 중앙값 | 지연 p95 |
|---|---|---|---|---|---|
| 12-10 13:38 | 407초 | 97행 | 65행 (67%) | 2.15초 | 9.99초 |
| 12-10 15:21 | 350초 | 101행 | 55행 (54%) | 1.66초 | 9.92초 |
| 12-11 14:31 | 406초 | 101행 | 55행 (54%) | 1.54초 | 4.24초 |
| 12-11 14:38 | 613초 | 250행 | 103행 (41%) | 1.68초 | 5.45초 |

- 화자 배정은 번호가 붙은 비율입니다. **맞게 붙었는지를 뜻하는 정확도가 아닙니다.** 정답 라벨이 없어 정확도와 문자 오류율(CER)은 아직 측정하지 못했습니다.
- 지연은 발화가 끝난 시각(추정)부터 자막이 출력될 때까지입니다. 5초 미만 발화의 중앙값은 1.40초(379행), 5초 이상은 3.72초(170행)로 발화가 길수록 늦습니다.

## 7. LLM 활용 과정

| 단계 | 도구 | 한 일 |
|---|---|---|
| 프로그램 개발 (12/3~12/10) | ChatGPT | 코드 생성과 수정, 로그를 바탕으로 한 오류 분석 |
| 제출 준비 (12/13) | Claude Code | 소스와 로그 분석, 샘플 데모·테스트·문서·발표자료 작성 |

소스에 남아 있는 개발 이력은 다음과 같습니다.

| 날짜 | 변경 |
|---|---|
| 12/3 | TalkNet과 Light-ASD 비교, 입술 랜드마크 추가 |
| 12/7 | 얼굴 재식별(ReID), 단어 단위 화자 배정, 판정 진단 로그 |
| 12/8 | v5: 늦게 도착한 발화 점수를 기다려 다시 판정, 말풍선 표시 시간 보정 |
| 12/10 | v6: 오디오 시계 수정 |

### 핵심 프롬프트

Claude Code에 실제로 입력한 요청입니다(앞의 과제 공지문 첨부는 생략).

> C:\speaker_tracking 폴더의 화자 인식 프로그램을 과제로

> 목표는 화자인식 프로그램이고, 개발은 pc에서, 배포는 jetson orin nano 8GB 엣지에서 실행, 실제 테스트는 최대 4인의 대화를 테스트를 함

> 귀가 안들리는 장애인들의 학습능률향상을 위한 방안으로 기획. 기존에 티키타라는 프로그래밍 있으나 서버베이스(클라우드), 엣지컴퓨팅에서 서비스 가능하게 개발

> 아래 내용에 부합하는지 체크요망, github actions로 처리할수 있게

이 요청을 바탕으로 에이전트가 소스와 실제 세션 로그를 읽고, 수정 전후 로그를 비교하고, 장치 없이 같은 오류를 재현하는 데모와 자동 점검을 만들었습니다.

## 8. 문제 해결 과정

### 소리는 들어오는데 자막이 하나도 나오지 않음

| 단계 | 내용 |
|---|---|
| 증상 | 331초 동안 실행했지만 발화 0건, 자막 0건 |
| 로그 | 오디오 버퍼 16,488개 중 불연속 16,487회 |
| 원인 | 마이크가 녹음 시각(ADC)을 주지 않으면 v5는 버퍼마다 현재 시각으로 시계를 다시 맞췄습니다. 버퍼가 묶음으로 도착하면 시각이 어긋나고, 앱은 소리가 끊겼다고 판단해 발화 구간을 계속 초기화했습니다. |
| 수정 | v6는 처음 한 번만 시각을 맞추고 이후에는 받은 샘플 수로 시계를 진행합니다(`live.py`의 `_audio_callback`). |
| 확인 | v6 첫 세션(407초)에서 불연속 0회, 발화 102건. 샘플 데모에서도 1,692회·0건에서 0회·13건으로 재현됩니다. |

### 그 밖의 문제

| 문제 | 대응 | 상태 |
|---|---|---|
| 말한 사람과 말풍선이 다름 | 문장 전체 대신 단어별 근거로 배정하고, 근거가 약하면 `Unknown` | 개선 중 |
| 늦게 도착한 점수 때문에 미확인 처리 | 정해진 시간 안에서만 기다렸다가 다시 판정 | 적용 |
| 화면을 나갔다 오면 번호가 바뀜 | 얼굴 특징으로 같은 사람 재연결 | 적용 |
| 문서에 없는 옵션(`--live-chunk-sec`)으로 실행 오류 | README의 명령이 실제 옵션과 같은지 검사하는 테스트 추가 | 적용 |

## 9. 한계와 다음 단계

- 정답 라벨을 만들어 4인 대화의 화자 정확도와 CER을 측정해야 합니다.
- 긴 발화에서는 자막이 5~10초 늦을 수 있습니다.
- 마이크가 하나라서 동시에 말하면 목소리를 나누지 못합니다.
- Jetson Orin Nano 8GB에서 지연, 메모리, 발열을 측정해야 합니다.
- 청각장애 훈련생의 사용 평가가 필요합니다.

## 10. 폴더 구성

| 경로 | 내용 |
|---|---|
| `speaker_app/` | 프로그램 본체(v6) |
| `demo/`, `samples/` | 장치 없이 실행하는 데모와 샘플 입력 |
| `tests/` | 자동 테스트 |
| `tools/` | 세션 분석, 모델 비교, 샘플 생성, 제출 요건 점검 도구 |
| `.github/workflows/` | GitHub Actions 자동 점검 |
| `setup_*.py` | 모델 내려받기와 무결성 확인 |
| `requirements*.txt` | 의존성: `demo`(데모), `pc`(Windows), 기본(공통), `lips`(입술 추적) |
| `Dockerfile` | Jetson용 이미지 |
| `docs/` | 발표자료, 상세 설정, 시험 집계 |

사용한 외부 모델과 출처는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했습니다.
