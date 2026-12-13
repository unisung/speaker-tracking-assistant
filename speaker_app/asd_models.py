"""Model-specific inference behind a shared S3FD and ASD window pipeline."""
from pathlib import Path

from .light_asd import load_light_asd


def load_asd(config, device):
    if config.asd_model == "light-asd":
        return load_light_asd(config.asd_dir, config.asd_checkpoint, device)
    if config.asd_model != "talknet":
        raise ValueError(f"Unknown ASD model: {config.asd_model}")

    import torch
    from torch import nn

    root = Path(config.talknet_checkpoint).resolve()
    if not root.is_file():
        raise FileNotFoundError(f"{root}: 먼저 python setup_talknet.py를 실행하세요.")
    from vendor.talknet_backend.loss import lossA, lossAV, lossV
    from vendor.talknet_backend.talkNetModel import talkNetModel

    class TalkNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = talkNetModel()
            self.lossAV = lossAV()
            self.lossA = lossA()
            self.lossV = lossV()

    model = TalkNet()
    checkpoint = torch.load(root, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in checkpoint.items()}, strict=True)
    detector, _ = load_light_asd(config.asd_dir, config.asd_checkpoint, device, detector_only=True)
    return detector, model.to(device).eval()
