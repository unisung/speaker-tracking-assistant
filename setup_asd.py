"""Fetch the exact upstream revision and S3FD checkpoint used by the app."""
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "https://github.com/Junhua-Liao/Light-ASD.git"
REVISION = "ed38c232de5efe0261dbd68627c0ade7cdfe14eb"
S3FD_ID = "1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt"
S3FD_SHA256 = "d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491"


def valid_checkpoint(path):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == S3FD_SHA256


def main():
    target = Path(__file__).resolve().parent / "vendor" / "Light-ASD"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as folder:
            checkout = Path(folder) / "Light-ASD"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            subprocess.run(["git", "-C", str(checkout), "fetch", "--depth", "1", REPO,
                            REVISION], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"],
                           check=True)
            checkout.rename(target)
    actual = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"],
                                     text=True).strip()
    if actual != REVISION:
        raise SystemExit(f"{target} 커밋 불일치 ({actual}). 별도 폴더에서 다시 실행하세요.")
    face_weight = target / "model/faceDetector/s3fd/sfd_face.pth"
    if not valid_checkpoint(face_weight):
        import gdown

        with TemporaryDirectory(dir=face_weight.parent) as folder:
            temp = Path(folder) / face_weight.name
            gdown.download(id=S3FD_ID, output=str(temp))
            if not valid_checkpoint(temp):
                raise RuntimeError(f"S3FD 다운로드 실패. 공식 파일을 {face_weight}에 넣으세요.")
            temp.replace(face_weight)
    print(f"Light-ASD 준비 완료 ({actual})")


if __name__ == "__main__":
    main()
