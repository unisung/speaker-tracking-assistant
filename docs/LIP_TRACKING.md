# TalkNet과 입술 랜드마크 테스트

기존 화자 추적 앱을 Q로 종료합니다. ZIP에서 `speaker_app` 폴더를 `C:\speaker_tracking`에 덮어쓰고 `setup_lips.py`와 `requirements-lips.txt`를 같은 위치에 복사합니다.

```powershell
Set-Location "C:\speaker_tracking"
$py = ".\speaker_env\Scripts\python.exe"
& $py -m pip install --dry-run -r requirements-lips.txt
```

의존성 확인이 성공하면 동일한 `cv2` 파일을 제공하는 두 OpenCV 패키지가 겹치지 않도록 기존 OpenCV 패키지를 지우고 contrib 빌드를 설치합니다.

```powershell
& $py -m pip uninstall -y opencv-python
& $py -m pip install -r requirements-lips.txt
& $py setup_lips.py
& $py -m speaker_app --asd-model talknet --device cuda --camera 0 --audio-device 30 --whisper-model small --fast --lip-tracking
```

30은 사용 중인 USB 마이크 번호로 바꿉니다. 입에 표시되는 노란 점 6개가 입술 위치입니다. `Lip`은 최근 약 0.38초 동안의 입 벌어짐 변화량이며 확률이 아닙니다. `Lip=NA`는 랜드마크나 움직임을 계산할 관측이 아직 부족하다는 뜻입니다.

두 사람 모두 입이 가려지지 않게 앉아 A가 말할 때 A의 점과 B의 점이 각자의 입에 유지되는지 확인합니다. 이어서 B가 같은 길이의 문장을 말합니다. TalkNet에서 발화 점수가 양수이고, 비교 가능한 후보 중 한 얼굴의 입 움직임만 뚜렷한 경우에 한해 그 얼굴 점수를 보강합니다. 입 움직임만으로 화자를 정하지 않으므로 웃거나 씹는 동작이 보인다고 자동으로 말풍선을 붙이지 않습니다.

입술 랜드마크 모델은 CPU에서 추가로 실행됩니다. 같은 대본에서 `--lip-tracking`을 뺀 결과와 FPS, 오배정, 미배정을 비교할 수 있습니다. 이 절차는 Windows PC 기준입니다.
