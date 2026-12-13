"""Fetch the official Face Landmarker task asset for the optional lip tracker."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def main():
    path = Path(__file__).resolve().parent / "vendor" / "face_landmarker.task"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        print(path)
        return
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        download = Path(folder) / path.name
        urlretrieve(URL, download)
        if hashlib.sha256(download.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("Face Landmarker 가중치의 SHA-256이 예상값과 다릅니다.")
        download.replace(path)
    print(path)


if __name__ == "__main__":
    main()
