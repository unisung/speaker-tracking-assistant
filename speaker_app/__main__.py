import argparse
import math
import signal

from .live import LiveConfig, list_audio_devices, record_audio_check, start_live


def main():
    parser = argparse.ArgumentParser(description="4인 화자 추적 및 한국어 자막")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list-audio", action="store_true")
    actions.add_argument("--check-audio", action="store_true")
    actions.add_argument("--check-camera", action="store_true")
    actions.add_argument("--check-models", action="store_true")
    actions.add_argument("--check-reid", action="store_true", help="ReID 모델 및 OpenCV API 로딩 확인")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--audio-device", type=int)
    parser.add_argument("--audio-channel", type=int, default=0)
    parser.add_argument("--audio-sample-rate", type=int)
    parser.add_argument("--asd-model", choices=["light-asd", "talknet"], default="light-asd")
    parser.add_argument("--asd-dir", default="vendor/Light-ASD")
    parser.add_argument("--checkpoint", default="weight/finetuning_TalkSet.model")
    parser.add_argument("--offset", type=float, default=0,
                        help="A/V 상대 시각 보정(초); 양수는 오디오 시각을 나중으로 이동")
    parser.add_argument("--whisper-model", choices=["tiny", "base", "small", "medium", "turbo"],
                        default="small")
    parser.add_argument("--initial-prompt", default=LiveConfig.initial_prompt,
                        help="Whisper에 참고할 고유명사·용어; 예: 티키타. 예상 대화문은 넣지 마세요.")
    parser.add_argument("--whisper-device", choices=["auto", "cpu", "cuda"],
                        default=LiveConfig.whisper_device,
                        help="Whisper 실행 장치; auto는 --device로 선택한 ASD 장치를 따름")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--font", default=LiveConfig.font_path)
    parser.add_argument("--output", default="output")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--silence-ms", type=int, choices=range(200, 1001), metavar="200..1000",
                        help="발화 종료를 판단할 무음 길이(ms)")
    parser.add_argument("--max-utterance-sec", type=float, default=LiveConfig.max_utterance_sec,
                        metavar="2..12",
                        help="발화 조각의 최대 길이(2~12초); 짧게 설정하면 분할이 늘고 전사 문맥이 줄 수 있음")
    parser.add_argument("--bubble-seconds", type=float, default=LiveConfig.bubble_seconds,
                        metavar="1..30",
                        help="말풍선·하단 자막의 기본 만료 시간(1~30초); 얼굴 상태나 새 자막에 따라 먼저 숨겨질 수 있음")
    parser.add_argument("--speech-quality", action="store_true",
                        help="짧은 말 중간 쉼과 어절 경계를 보존하는 전사 설정")
    parser.add_argument("--fast", action="store_true", help="자막 확정 지연 단축 설정")
    parser.add_argument("--solo", action="store_true", help="화면에 보이는 한 사람만 말하는 환경")
    parser.add_argument("--lip-tracking", action="store_true", help="입술 랜드마크 표시와 화자 판정 보조")
    parser.add_argument("--lip-fallback", action="store_true", help="ASD 근거가 부족할 때 지속적인 입 움직임으로 보완")
    parser.add_argument("--save-audio", action="store_true")
    parser.add_argument("--debug-attribution", action="store_true",
                        help="ASD 점수·누락 원인·단어별 화자 판정을 events.jsonl에 추가 기록")
    parser.add_argument("--reid", choices=["auto", "on", "off"], default=LiveConfig.reid,
                        help="on: 얼굴 재식별 필수, auto: 모델이 없으면 기존 추적, off: 기존 추적")
    parser.add_argument("--reid-dir", default=LiveConfig.reid_dir)
    parser.add_argument("--reid-threshold", type=float, default=LiveConfig.reid_threshold,
                        help="동일 인물 cosine 유사도 하한; 현장 검증이 필요한 초기값")
    parser.add_argument("--reid-margin", type=float, default=LiveConfig.reid_margin,
                        help="1위와 2위 인물 유사도 차이 하한")
    parser.add_argument("--reid-retention-sec", type=float, default=LiveConfig.reid_retention_sec,
                        help="미등장 인물 특징 보존 시간; 0은 프로그램 종료까지")
    parser.add_argument("--reid-max-age-sec", type=float, default=LiveConfig.reid_max_result_age_sec,
                        help="늦게 도착한 얼굴 특징을 거부할 최대 경과 시간(초)")
    parser.add_argument("--show-track-id", action="store_true", help="Person ID 옆에 임시 추적 ID 표시")
    args = parser.parse_args()
    if args.lip_fallback and not args.lip_tracking:
        parser.error("--lip-fallback은 --lip-tracking과 함께 사용하세요.")
    if not math.isfinite(args.offset):
        parser.error("--offset은 유한한 초 단위 숫자여야 합니다.")
    if not math.isfinite(args.max_utterance_sec) or not 2 <= args.max_utterance_sec <= 12:
        parser.error("--max-utterance-sec은 2~12초 범위의 유한값이어야 합니다.")
    if not math.isfinite(args.bubble_seconds) or not 1 <= args.bubble_seconds <= 30:
        parser.error("--bubble-seconds는 1~30초 범위의 유한값이어야 합니다.")
    if not math.isfinite(args.reid_threshold) or not 0 < args.reid_threshold <= 1:
        parser.error("--reid-threshold는 0보다 크고 1 이하인 유한값이어야 합니다.")
    if not math.isfinite(args.reid_margin) or not 0 <= args.reid_margin <= 1:
        parser.error("--reid-margin은 0~1의 유한값이어야 합니다.")
    if not math.isfinite(args.reid_retention_sec) or args.reid_retention_sec < 0:
        parser.error("--reid-retention-sec은 0 이상의 유한값이어야 합니다.")
    if not math.isfinite(args.reid_max_age_sec) or args.reid_max_age_sec <= 0:
        parser.error("--reid-max-age-sec은 0보다 큰 유한값이어야 합니다.")
    cfg = LiveConfig(
        asd_model=args.asd_model, asd_dir=args.asd_dir, asd_checkpoint=args.checkpoint,
        video_device=args.camera, audio_device=args.audio_device,
        audio_channel=args.audio_channel, audio_sample_rate=args.audio_sample_rate,
        audio_video_offset_sec=args.offset, device=args.device, whisper_model=args.whisper_model,
        whisper_device=args.whisper_device, initial_prompt=args.initial_prompt,
        max_utterance_sec=args.max_utterance_sec,
        bubble_seconds=args.bubble_seconds,
        video_width=args.width, video_height=args.height, headless=args.headless,
        font_path=args.font, log_dir=args.output, save_utterance_audio=args.save_audio,
        debug_attribution=args.debug_attribution,
        assume_single_speaker=args.solo, lip_tracking=args.lip_tracking, lip_fallback=args.lip_fallback,
        reid=args.reid, reid_dir=args.reid_dir, reid_threshold=args.reid_threshold,
        reid_margin=args.reid_margin, reid_retention_sec=args.reid_retention_sec,
        reid_max_result_age_sec=args.reid_max_age_sec,
        show_track_id=args.show_track_id,
    )
    if args.fast:
        cfg.beam_size = None
        cfg.silence_sec = .36
        cfg.asd_wait_sec = .25
        cfg.detection_scales = (.8,)
    if args.speech_quality:
        cfg.beam_size = 5
        cfg.silence_sec = .52
        cfg.word_vad_context_sec = .10
    if args.silence_ms is not None:
        cfg.silence_sec = args.silence_ms / 1000
    if args.list_audio:
        list_audio_devices()
    elif args.check_audio:
        record_audio_check(cfg)
    elif args.check_camera:
        import os
        import cv2

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
        camera = cv2.VideoCapture(args.camera, backend)
        try:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"카메라 {args.camera}에서 프레임을 읽지 못했습니다.")
            print(f"카메라 {args.camera} / {camera.getBackendName()} / {frame.shape[1]}x{frame.shape[0]}")
        finally:
            camera.release()
    elif args.check_reid:
        from .face_reid import SFaceEncoder
        try:
            SFaceEncoder(cfg.reid_dir)
        except (RuntimeError, FileNotFoundError) as exc:
            parser.exit(1, f"ReID 확인 실패: {exc}\n")
        print(f"YuNet / SFace 로딩 완료 (CPU, {cfg.reid_dir}). 실제 재진입 정확도는 별도 테스트하세요.")
    elif args.check_models:
        import os
        import torch
        import whisper

        from .asd_models import load_asd

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        load_asd(cfg, device)
        whisper_device = device if cfg.whisper_device == "auto" else cfg.whisper_device
        model = whisper.load_model(cfg.whisper_model, device=whisper_device,
                                   download_root=os.getenv("WHISPER_CACHE"))
        assert model.is_multilingual, "한국어에는 다국어 모델이 필요합니다."
        print(f"{cfg.asd_model} / S3FD 로딩 완료 ({device}); Whisper {cfg.whisper_model} 로딩 완료 ({whisper_device})")
    else:
        # Docker sends SIGTERM on stop. Use the existing graceful shutdown path.
        def interrupt(_signal, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        start_live(cfg)


if __name__ == "__main__":
    main()
