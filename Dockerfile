ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3-igpu
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    WHISPER_CACHE=/cache/whisper

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libportaudio2 alsa-utils libgl1 libglib2.0-0 fonts-nanum \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda)" \
    && python -c "import torch, torchvision; from pathlib import Path; Path('/tmp/torch-constraints.txt').write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')" \
    && python -m pip install --no-cache-dir -c /tmp/torch-constraints.txt \
       -r requirements.txt opencv-python-headless==4.11.0.86 \
    && python -c "import torch, cv2, scipy, sounddevice, webrtcvad, whisper; assert torch.version.cuda"

COPY speaker_app ./speaker_app
COPY vendor/Light-ASD ./vendor/Light-ASD
RUN test -s vendor/Light-ASD/weight/finetuning_TalkSet.model \
    && test -s vendor/Light-ASD/model/faceDetector/s3fd/sfd_face.pth
ENTRYPOINT ["python", "-m", "speaker_app"]
CMD ["--headless", "--device", "cuda", "--whisper-model", "base"]
