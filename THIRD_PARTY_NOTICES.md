# 외부 코드와 모델

이 저장소에는 아래 모델의 가중치와 원본 코드를 넣지 않았습니다. `setup_*.py`가 지정된 버전을 공식 위치에서 내려받습니다. 사용 조건은 각 프로젝트의 라이선스를 따릅니다.

| 구성 요소 | 용도 | 출처 |
|---|---|---|
| TalkNet-ASD | 얼굴별 발화 여부 판정 | https://github.com/TaoRuijie/TalkNet-ASD |
| Light-ASD, S3FD | 얼굴 검출, 가벼운 발화 판정 대안 | https://github.com/Junhua-Liao/Light-ASD |
| OpenAI Whisper | 한국어 음성 인식 | https://github.com/openai/whisper |
| YuNet, SFace | 얼굴 재식별 | https://github.com/opencv/opencv_zoo |
| MediaPipe Face Landmarker | 입술 랜드마크(선택) | https://ai.google.dev/edge/mediapipe |
| WebRTC VAD | 음성 구간 검출 | https://pypi.org/project/webrtcvad-wheels/ |

`samples/demo_conversation.wav`는 Windows 내장 한국어 TTS로 합성한 음성입니다. 실제 시험 참가자의 음성·영상·발언 내용은 저장소에 포함하지 않았습니다.
