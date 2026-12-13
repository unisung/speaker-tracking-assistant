"""Prepare the pinned official TalkNet inference sources and checkpoint."""
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "https://github.com/TaoRuijie/TalkNet-ASD.git"
REVISION = "6d6821479af485e251c4991487e40573b42181b4"
CHECKPOINT_ID = "1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea"
CHECKPOINT_SHA256 = "d985ddd07dca08864a28337726f5b7d91b6426bebc7327f0e9b21cf9ff1cc937"


def valid_weights(path):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == CHECKPOINT_SHA256


def main():
    target = Path(__file__).resolve().parent / "vendor" / "talknet_backend"
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / "pretrain_TalkSet.model"
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder)
        revision_file = target / "revision.txt"
        installed = revision_file.read_text().strip() if revision_file.is_file() else ""
        if installed != REVISION:
            checkout = temp / "TalkNet-ASD"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            subprocess.run(["git", "-C", str(checkout), "fetch", "--depth", "1", REPO, REVISION], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"], check=True)
            for name in ("loss.py", "LICENSE.md"):
                shutil.copyfile(checkout / name, target / name)
            for name in ("talkNetModel.py", "visualEncoder.py", "audioEncoder.py", "attentionLayer.py"):
                source = (checkout / "model" / name).read_text(encoding="utf-8")
                # Use package-relative imports so the shared S3FD can use Light-ASD's model namespace.
                (target / name).write_text(source.replace("from model.", "from ."), encoding="utf-8")
            (target / "__init__.py").touch()
            (target / "revision.txt").write_text(REVISION + "\n")
        if not valid_weights(checkpoint):
            import gdown

            downloaded = temp / checkpoint.name
            gdown.download(id=CHECKPOINT_ID, output=str(downloaded))
            if not valid_weights(downloaded):
                raise RuntimeError(f"공식 TalkNet 가중치 다운로드 또는 SHA-256 확인 실패: {checkpoint}")
            downloaded.replace(checkpoint)
    print(f"TalkNet 준비 완료 ({REVISION})")


if __name__ == "__main__":
    main()
