# 웹캠 4인 화자 추적과 한국어 자막

웹캠 한 대와 웹캠 마이크 또는 USB 마이크 한 개로 순차 발화를 인식합니다. PC에서는 얼굴 ID와 자막을 영상에 표시합니다. Jetson 기본 실행에서는 터미널과 CSV/TXT에 화자별 자막을 출력합니다.

| 처리 단계 | 구현 | 출력 |
|---|---|---|
| 얼굴 검출 및 추적 | S3FD와 위치 기반 ID 연결, 한 프레임 최대 4명 | `Person 1` 등의 세션 내 ID |
| 발화 구간 검출 | WebRTC VAD, 선택한 입력 채널을 16 kHz로 변환 | 음성 시작·종료 시각 |
| 화면 속 발화자 판별 | Light-ASD TalkSet, 동일 시간창의 얼굴 영상과 오디오 MFCC | 얼굴별 점수와 후보 간 점수 차이 |
| 한국어 전사 | 다국어 Whisper, `language="ko"`, 단어 시각 사용 | 시각별 한국어 텍스트 |
| 화자와 텍스트 연결 | 발화 당시의 ASD 이력으로 배정 | `Person N` 또는 근거 부족 시 `Unknown` |

첨부한 수정 버전 4의 시간 기반 화자 배정, 음성 수집 스레드, 1초 MFCC와 영상 프레임 길이 보정을 가져왔습니다. OpenCV의 카메라 수신 시각과 마이크 ADC 시각에는 장치별 지연 차이가 있을 수 있습니다. `--offset +0.15`는 오디오 시각을 150 ms 뒤로 이동합니다.

## 1. Windows PC에서 환경 만들기

Windows 10/11, Python **3.10 x64**, Git, NVIDIA 드라이버를 사용합니다. PowerShell에서 압축을 푼 뒤 `speaker_tracking` 폴더로 이동하세요. 다음 명령은 가상환경을 활성화하지 않고도 실행됩니다.

```powershell
py -3.10 -m venv speaker_env
$py = ".\speaker_env\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements-pc.txt
& $py -m pip check
nvidia-smi
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.version.cuda); print(torch.ones(1, device='cuda'))"
```

이 프로젝트의 실시간 실행은 PCM 배열을 Whisper에 직접 전달합니다. Whisper CLI로 파일 전사를 추가할 때는 FFmpeg도 설치하세요.

## 2. 카메라와 마이크를 각각 확인하기

```powershell
& $py -m speaker_app --check-camera --camera 0
& $py -m speaker_app --list-audio
# 예시의 3을 목록에 나온 웹캠 마이크 또는 USB 마이크 번호로 변경
& $py -m speaker_app --check-audio --audio-device 3
```

카메라 0이 다른 카메라면 1을 시도합니다. 오디오 3과 카메라 0은 서로 독립된 번호입니다. 오디오 번호 생략 시 OS 기본 입력을 사용합니다. 저장된 `output/selected_input_check.wav`를 재생해 각 자리에서 말한 내용이 들리는지 확인합니다. 입력이 스테레오이고 첫 채널이 무음이면 `--audio-channel 1`을 시험합니다. 기본 44.1 또는 48 kHz 입력은 내부에서 16 kHz로 바뀝니다.

## 3. 모델 준비 및 4인 실행

```powershell
& $py setup_asd.py
& $py -m speaker_app --check-models --device cuda --whisper-model small
& $py -m speaker_app --camera 0 --audio-device 3 --device cuda --whisper-model small
```

최초 모델 로딩 시 인터넷이 필요합니다. S3FD 자동 다운로드가 실패하면 [Light-ASD가 지정한 S3FD 파일](https://drive.google.com/uc?id=1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt)을 받아 `vendor/Light-ASD/model/faceDetector/s3fd/sfd_face.pth`에 넣습니다. 실행 직후 네 얼굴의 ID가 표시된 뒤 첫 발화를 시작합니다. GUI는 `Q`로 종료합니다. 로그는 `output/<세션>/` 아래에 저장됩니다. 기본값은 발화 WAV 미저장이며 필요할 때 `--save-audio`를 붙입니다.

노트북을 쓰려면 `& $py -m ipykernel install --user --name speaker_env --display-name "Python (speaker_env)"` 실행 후 `01_PC_4speakers.ipynb`에서 해당 커널을 선택합니다.

## 4. Jetson Orin Nano에서 Docker 빌드 및 실행

JetPack **6.2 계열**과 NVIDIA 컨테이너 런타임을 기준으로 작성했습니다. PC에서 검증한 프로젝트와 `vendor/Light-ASD`를 Jetson으로 함께 복사합니다. 배포 패키지에는 소스와 Dockerfile이 들어 있습니다. 이미지는 Jetson에서 ARM64로 빌드합니다.

```bash
uname -m
cat /etc/nv_tegra_release
docker info --format '{{json .Runtimes}}'
ls /dev/video* /dev/snd/*
docker build -t speaker-tracker:jetson .
mkdir -p output cache
```

`aarch64`, Jetson Linux R36 계열, `nvidia` 런타임을 확인합니다. Jetson에서 USB 웹캠과 마이크를 연결하고 다음 예시의 `/dev/video0`을 실제 장치에 맞춥니다. V4L2 장치 번호는 `v4l2-ctl --list-devices`, 오디오 하드웨어는 `arecord -l`로 확인할 수 있습니다(필요 시 호스트에 `v4l-utils` 설치).

```bash
docker run --rm --runtime=nvidia --device /dev/video0:/dev/video0 \
  speaker-tracker:jetson --check-camera --camera 0

docker run --rm --runtime=nvidia --device /dev/snd \
  speaker-tracker:jetson --list-audio

# 2는 컨테이너의 --list-audio에서 확인한 번호로 교체
docker run --rm --runtime=nvidia --device /dev/snd \
  -v "$PWD/output:/app/output" speaker-tracker:jetson --check-audio --audio-device 2

docker run --rm --runtime=nvidia -v "$PWD/cache:/cache" \
  speaker-tracker:jetson --check-models --device cuda --whisper-model base

docker run --rm -it --stop-timeout 40 --runtime=nvidia \
  --device /dev/video0:/dev/video0 --device /dev/snd \
  -v "$PWD/output:/app/output" -v "$PWD/cache:/cache" \
  speaker-tracker:jetson --headless --camera 0 --audio-device 2 \
  --device cuda --whisper-model base
```

컨테이너에서는 ALSA 장치 번호가 호스트나 Windows와 다를 수 있습니다. 다른 호스트 프로그램이 장치를 점유했으면 해당 앱을 닫은 뒤 다시 확인합니다. Jetson은 `base`로 시작하고, `tegrastats`와 `events.jsonl`을 보며 CPU·메모리·지연을 기록합니다. 성능 여유가 있으면 같은 녹음으로 `small`과 비교합니다. 최초 다운로드 이후 캐시 볼륨을 재사용할 수 있습니다. 실시간 실행은 Ctrl+C로 종료합니다.

## 5. 4인 교대 발화 검증

| 실험 | 방법 | 기록할 항목 |
|---|---|---|
| 장치 점검 | 한 명씩 가까이/각 자리에서 말하고 WAV 재생 | 선택 장치, 음량, 클리핑 |
| 정면 순차 발화 | 4명이 A→B→C→D 순으로 세 문장씩 말하기 | 올바른 화자, 잘못 배정, Unknown을 각각 집계 |
| 빠른 교대와 화면 밖 발화 | 발화 간격을 줄이고 화면 밖에서도 발화 | 화자 변경 시점, Unknown, 출력 지연 |
| 조명·가림·겹침 | 고개 돌림, 자리 이동, 두 사람이 동시에 말하기 | ID 변경과 미배정 빈도 |
| PC와 Jetson 비교 | 같은 자리와 대본으로 반복 | 한글 CER, 지연 P50/P95, ASR RTF, vision FPS, 최대 메모리 |

CER는 기준 대본과 전사 결과를 같은 규칙으로 공백·구두점 정규화한 뒤 문자 편집 거리를 기준 문자 수로 나눕니다. `transcripts.csv`의 지연은 해당 구간의 발화 종료 추정 시각부터 결과 출력까지입니다. 단일 마이크는 동시 발화의 음성이 섞이며, 화면 밖 발화·긴 가림·교차 이동에서는 화자 근거가 부족하거나 ID가 바뀔 수 있습니다. 얼굴이 작아지면 먼저 좌석 배치와 렌즈 시야를 조정합니다. `Unknown`이 많으면 먼저 네 얼굴 검출 여부, vision FPS, ASD 실행 수, 마이크 입력과 A/V 오프셋을 확인합니다.

## 프로젝트 파일

- `speaker_app/` — 장치 진단, 미디어 수집, ASD, 한국어 전사, 표시와 기록
- `setup_asd.py` — 지정 커밋과 S3FD 가중치 준비
- `requirements*.txt` — 공통 및 Windows 개발 의존성
- `01_PC_4speakers.ipynb` — Windows 실습 진입점
- `Dockerfile` — Jetson ARM64 이미지 정의

참조 문서

- [Light-ASD 모델과 가중치](https://github.com/Junhua-Liao/Light-ASD)
- [OpenAI Whisper 다국어 모델](https://github.com/openai/whisper)
- [PyTorch 설치 조합](https://pytorch.org/get-started/previous-versions/)
- [NVIDIA Jetson PyTorch 호환표](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)
- [NVIDIA Jetson에서 사용하는 iGPU 컨테이너 예](https://forums.developer.nvidia.com/t/suboptimal-pytorch-performance-on-jetson-orin-nano-super/359638)

## 두 사람 대화 테스트용 업데이트

기존 설치에 덮어쓸 때는 앱을 Q로 종료한 뒤 이 ZIP의 `speaker_app` 폴더를 `C:\speaker_tracking`에 덮어씁니다. 기존 가상환경과 가중치를 재사용합니다.

- 하단에 화자 확정과 미확인 자막을 모두 표시합니다. 최신 두 자막이 표시되며, 전체 승인 결과는 CSV/TXT에서 확인할 수 있습니다.
- 25 fps ASD 입력 형식을 유지하면서 실제 프레임이 약 8–12 fps인 구간도 시각 간격 검사를 거쳐 처리합니다. 큰 프레임 공백은 제외합니다. 실제 환경에서 화자 정확도 비교가 필요합니다.
- 얼굴이 마지막으로 보인 위치와 새 얼굴 상자가 충분히 겹치면 최대 3초 동안 기존 ID를 재사용합니다. 다른 위치로 돌아오거나 3초를 넘기면 새 ID가 나올 수 있습니다. 같은 위치에 다른 사람이 들어오면 ID가 이어질 수 있습니다.
- 두 사람을 카메라와 마이크에서 비슷한 거리에 앉히고 A→B→A→B 순서로 한 문장씩 말합니다. 한 문장마다 2–3초 쉰 뒤 하단 자막과 CSV의 Person ID를 확인합니다. 실제 입력 원음을 함께 비교할 때만 `--save-audio`를 사용합니다.

## 저지연 실행과 한 사람 테스트

앱을 종료하고 새 ZIP의 `speaker_app`을 기존 폴더에 덮어씁니다. 노트북 사용 중이면 커널을 재시작합니다.

```powershell
Set-Location "C:\speaker_tracking"
$py = ".\speaker_env\Scripts\python.exe"
& $py -m speaker_app --camera 0 --audio-device 30 --device cuda --whisper-model small --fast
& $py -m speaker_app --camera 0 --audio-device 30 --device cuda --whisper-model small --fast --solo
```

30은 실제 마이크 번호로 바꿉니다. 두 번째 명령의 `--solo`는 화면에 보이는 한 사람만 말할 때 사용합니다. ASD가 화자를 확정하지 못해도 발화 시각에 동일한 얼굴 한 개가 계속 보이면 그 ID를 붙이며 CSV 사유는 `assumed_single_visible`입니다. 화면 밖 목소리가 섞인 환경에서는 이 모드를 끕니다. 노트북에서는 `CFG.assume_single_speaker = True`로 설정할 수 있습니다.

화면 미리보기는 최신 캡처 프레임을 표시합니다. 추적 좌표가 오래되면 상자를 잠시 숨깁니다. `--fast`는 무음 대기 360 ms, ASD 추가 대기 최대 250 ms, 탐색 폭 축소, 얼굴 검출 단일 스케일을 적용합니다. 발화 사이가 짧으면 자막이 더 잘게 끊길 수 있고, 작은 얼굴과 발음이 불명확한 구간에서는 성능 차이가 있을 수 있습니다. 실제 자막 지연은 CSV의 `latency_sec`로 비교합니다.

마이크 하나에 세 사람 목소리가 섞인 경우 현재 Whisper 경로로는 세 개의 독립 자막이 생성되지 않습니다. 신뢰성 있는 동시 자막이 필요하면 인원별 독립 입력 채널과 채널별 VAD·STT, 채널과 Person ID의 매핑이 필요합니다.

## Light-ASD와 TalkNet 실시간 비교

기존 앱을 Q로 종료하고 새 ZIP의 `speaker_app` 폴더를 덮어쓴 후, `setup_talknet.py`, `tools/compare_asd.py`, `README.md`를 프로젝트 루트에 복사합니다. 기존 가상환경과 Light-ASD/S3FD 가중치를 사용합니다. TalkNet만 최초 준비가 필요합니다.

```powershell
Set-Location "C:\speaker_tracking"
$py = ".\speaker_env\Scripts\python.exe"
& $py setup_talknet.py
& $py -m speaker_app --check-models --device cuda --whisper-model small --asd-model talknet
```

아래 예시의 30을 실제 마이크 번호로 바꿉니다. 한 명령씩 실행하고 매번 Q로 종료합니다.

```powershell
& $py -m speaker_app --camera 0 --audio-device 30 --device cuda --whisper-model small --fast --asd-model light-asd --output output/light-asd
& $py -m speaker_app --camera 0 --audio-device 30 --device cuda --whisper-model small --fast --asd-model talknet --output output/talknet
& $py tools/compare_asd.py
```

- 두 모델에 같은 S3FD, 카메라 해상도, 녹음 장치, 한국어 Whisper, 1초 ASD 창, 25 fps 모델 입력 격자와 판정 기준을 적용합니다. TalkNet은 공식 교차 어텐션 추론을 사용합니다. 두 체크포인트의 로짓이 동일하게 보정되어 있지 않으므로, 이 결과는 같은 초기 설정에서의 비교입니다.
- 두 사람이 화면에 함께 들어온 상태에서 좌석과 얼굴 ID를 확인합니다. A → B → A → B 순으로 각자 다른 문장을 말하고, 매 문장 뒤 2~3초 쉽니다. 두 버전 모두 같은 문장과 순서를 반복합니다. 3~4인 시험도 같은 방식으로 진행합니다. 피험자별 실제 ID를 확인해 각 문장을 정배정, 오배정, 미배정, 전사 누락으로 기록합니다. 자동 집계의 미배정률은 전사된 행을 기준으로 하며 오배정과 전사 누락은 따로 확인해야 합니다.
- 비교 명령은 최신 완료 세션 기준입니다. 여러 번 반복했으면 두 세션 폴더를 `tools/compare_asd.py`에 순서대로 전달할 수 있습니다. 말풍선 P50/P95는 인식된 구간의 종료 추정 시각부터 첫 GUI 표시 요청까지입니다. 실제 모니터 픽셀 출력 시점은 포함하지 않습니다.
- Docker의 기존 기본값은 Light-ASD입니다. Jetson에서 TalkNet을 선택할 때는 준비한 `vendor/talknet_backend` 폴더를 컨테이너의 `/app/vendor/talknet_backend`로 읽기 전용 마운트하고 실행 옵션에 `--asd-model talknet`을 추가합니다. 기본 Docker 구성은 headless이며 GUI 말풍선 비교는 Windows에서 진행합니다.

[공식 TalkNet 소스 및 체크포인트 안내](https://github.com/TaoRuijie/TalkNet-ASD)
