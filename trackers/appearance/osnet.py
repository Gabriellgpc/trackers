# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
#
# Clean-room re-implementation of OSNet (Omni-Scale Network) for person
# re-identification, based on the architecture described in:
#
#   Zhou et al., "Omni-Scale Feature Learning for Person
#   Re-Identification", ICCV 2019. arXiv:1905.00953
#
# This implementation does NOT copy code from torchreid or any
# GPL/AGPL-licensed repository.
# ------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_INPUT_HEIGHT = 256
_INPUT_WIDTH = 128

_WEIGHTS_REGISTRY: dict[str, dict[str, str]] = {
    "imagenet": {
        "url": (
            "https://huggingface.co/CondadosAI/osnet-trackers"
            "/resolve/main/osnet_x1_0_imagenet.pth"
        ),
        "md5": "1bdde4fcc6adc674d64fcfb0b9253ff1",
    },
    "sportsmot": {
        "url": (
            "https://huggingface.co/CondadosAI/osnet-trackers"
            "/resolve/main/sports_model.pth.tar-60"
        ),
        "md5": "10292fd800d827ef744d21f74e4a0e9b",
    },
}

_CACHE_DIR = Path.home() / ".cache" / "trackers" / "models"


# -----------------------------------------------------------------------
# OSNet architecture building blocks
# -----------------------------------------------------------------------


def _build_osnet_x1_0(num_classes: int = 1) -> Any:
    """Construct an OSNet x1.0 model.

    Returns a PyTorch ``nn.Module`` with 512-dim feature output.

    Args:
        num_classes: Number of classification heads.  Set to 1 for
            feature-extraction only (classifier is discarded).
    """
    import torch
    import torch.nn as nn

    # -- Primitives -------------------------------------------------------

    class _ConvBnRelu(nn.Module):
        def __init__(
            self,
            in_c: int,
            out_c: int,
            k: int,
            s: int = 1,
            p: int = 0,
            groups: int = 1,
        ) -> None:
            super().__init__()
            self.conv = nn.Conv2d(
                in_c, out_c, k, stride=s, padding=p, bias=False, groups=groups
            )
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class _Conv1x1(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class _Conv1x1Linear(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x))

    class _LightConv3x3(nn.Module):
        """1x1 (linear) + depthwise 3x3 (nonlinear)."""

        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False, groups=out_c)
            self.bn = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    # -- Channel Gate -----------------------------------------------------

    class _ChannelGate(nn.Module):
        def __init__(self, in_c: int, num_gates: int, reduction: int = 16) -> None:
            super().__init__()
            mid = in_c // reduction
            self.global_pool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(in_c, mid, 1, bias=True)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(mid, num_gates, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = self.global_pool(x)
            g = self.relu(self.fc1(g))
            g = torch.sigmoid(self.fc2(g))
            return x * g

    # -- OSBlock (Omni-Scale Residual Block) ------------------------------

    class _OSBlock(nn.Module):
        """4 parallel LightConv3x3 streams (scales 1-4) + shared gate."""

        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            mid = out_c // 4
            self.conv1 = _Conv1x1(in_c, mid)

            # 4 parallel streams with 1, 2, 3, 4 depthwise conv layers
            # Named conv2a/b/c/d to match torchreid checkpoint keys
            self.conv2a = _LightConv3x3(mid, mid)
            self.conv2b = nn.Sequential(
                _LightConv3x3(mid, mid), _LightConv3x3(mid, mid)
            )
            self.conv2c = nn.Sequential(
                _LightConv3x3(mid, mid),
                _LightConv3x3(mid, mid),
                _LightConv3x3(mid, mid),
            )
            self.conv2d = nn.Sequential(
                _LightConv3x3(mid, mid),
                _LightConv3x3(mid, mid),
                _LightConv3x3(mid, mid),
                _LightConv3x3(mid, mid),
            )

            # Single shared channel gate applied to each stream
            self.gate = _ChannelGate(mid, mid)

            self.conv3 = _Conv1x1Linear(mid, out_c)

            self.downsample: nn.Module | None = None
            if in_c != out_c:
                self.downsample = _Conv1x1Linear(in_c, out_c)

            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x
            x1 = self.conv1(x)

            x2 = (
                self.gate(self.conv2a(x1))
                + self.gate(self.conv2b(x1))
                + self.gate(self.conv2c(x1))
                + self.gate(self.conv2d(x1))
            )

            out = self.conv3(x2)

            if self.downsample is not None:
                identity = self.downsample(identity)

            return self.relu(out + identity)

    # -- Full OSNet -------------------------------------------------------

    class _OSNet(nn.Module):
        def __init__(self, num_classes: int = 1) -> None:
            super().__init__()
            channels = [64, 256, 384, 512]

            # Stem
            self.conv1 = _ConvBnRelu(3, channels[0], k=7, s=2, p=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

            # Stage 2: conv2 (with spatial reduction)
            # Transition wrapped in Sequential to match torchreid keys
            self.conv2 = nn.Sequential(
                _OSBlock(channels[0], channels[1]),
                _OSBlock(channels[1], channels[1]),
                nn.Sequential(_Conv1x1(channels[1], channels[1])),
                nn.AvgPool2d(2, stride=2),
            )

            # Stage 3: conv3 (with spatial reduction)
            self.conv3 = nn.Sequential(
                _OSBlock(channels[1], channels[2]),
                _OSBlock(channels[2], channels[2]),
                nn.Sequential(_Conv1x1(channels[2], channels[2])),
                nn.AvgPool2d(2, stride=2),
            )

            # Stage 4: conv4 (no spatial reduction)
            self.conv4 = nn.Sequential(
                _OSBlock(channels[2], channels[3]),
                _OSBlock(channels[3], channels[3]),
            )

            self.conv5 = _Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)

            self.fc = nn.Sequential(
                nn.Linear(channels[3], 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
            )

            self.classifier = nn.Linear(512, num_classes)
            self.feature_dim = 512

            self._init_weights()

        def _init_weights(self) -> None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(
                        m.weight, mode="fan_out", nonlinearity="relu"
                    )
                elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv1(x)
            x = self.maxpool(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.global_avgpool(x)
            x = x.flatten(1)
            x = self.fc(x)
            return x

    return _OSNet(num_classes)


# -----------------------------------------------------------------------
# OSNetExtractor — public API
# -----------------------------------------------------------------------


class OSNetExtractor:
    """OSNet x1.0 appearance extractor for person re-identification.

    Clean-room implementation of the OSNet architecture producing
    512-dimensional embeddings. Supports two weight presets:

    - ``"imagenet"``: Base ImageNet-pretrained weights (general features).
    - ``"sportsmot"``: Fine-tuned on SportsMOT crops by the Deep-EIoU
      authors — this is what the Deep HM-SORT paper uses.

    Weights are auto-downloaded from HuggingFace Hub on first use.

    Requires: ``pip install 'trackers[appearance]'``

    Args:
        weights: ``str`` specifying weight preset (``"imagenet"`` or
            ``"sportsmot"``). Default: ``"imagenet"``.
        weights_path: ``str`` or ``Path`` to a custom checkpoint file.
            When provided, ``weights`` is ignored and no download
            occurs. The checkpoint must contain a ``"state_dict"`` key
            or be a raw state dict. Default: ``None``.
        device: ``str`` specifying PyTorch device. If ``None``,
            auto-detected. Default: ``None``.
        batch_size: ``int`` specifying maximum crops per forward pass.
            Default: ``32``.

    Raises:
        ImportError: If ``torch`` is not installed.
        ValueError: If ``weights`` is not in the registry and
            ``weights_path`` is not provided.
    """

    def __init__(
        self,
        weights: str = "imagenet",
        weights_path: str | Path | None = None,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch is required for OSNetExtractor. "
                "Install with: pip install 'trackers[appearance]'"
            ) from exc

        self.batch_size = batch_size

        if device is None:
            from trackers.utils.device import _best_device

            self._device = _best_device()
        else:
            self._device = torch.device(device)

        self._model = _build_osnet_x1_0(num_classes=1)
        self._load_weights(weights, weights_path)
        self._model.to(self._device)
        self._model.eval()

    def extract(self, crops: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Extract L2-normalized 512-dim embeddings from BGR image crops.

        Args:
            crops: List of BGR image crops with shape ``(H, W, 3)``.

        Returns:
            L2-normalized embedding array of shape ``(len(crops), 512)``.
        """
        import torch

        if len(crops) == 0:
            return np.empty((0, 512), dtype=np.float32)

        all_embeddings: list[NDArray[np.float32]] = []

        for start in range(0, len(crops), self.batch_size):
            batch_crops = crops[start : start + self.batch_size]
            batch_np = self._preprocess(batch_crops)
            batch_tensor = torch.from_numpy(batch_np).to(self._device)

            with torch.no_grad():
                features = self._model(batch_tensor)

            all_embeddings.append(features.cpu().numpy().astype(np.float32))

        result = np.concatenate(all_embeddings, axis=0)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        return (result / np.maximum(norms, 1e-6)).astype(np.float32)

    @staticmethod
    def _preprocess(crops: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Resize, normalize, and batch crops into NCHW float32 array."""
        batch = np.empty((len(crops), 3, _INPUT_HEIGHT, _INPUT_WIDTH), dtype=np.float32)
        for i, crop in enumerate(crops):
            img = cv2.resize(crop, (_INPUT_WIDTH, _INPUT_HEIGHT))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_f = img.astype(np.float32) / 255.0
            img_f = (img_f - _IMAGENET_MEAN) / _IMAGENET_STD
            batch[i] = img_f.transpose(2, 0, 1)
        return batch

    def _load_weights(
        self,
        weights: str,
        weights_path: str | Path | None,
    ) -> None:
        """Load checkpoint, handling torchreid format and key mismatches."""
        import torch

        if weights_path is not None:
            ckpt_path = Path(weights_path)
        else:
            ckpt_path = self._resolve_weights(weights)

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Strip 'module.' prefix from DataParallel training
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            key = k.removeprefix("module.")
            cleaned[key] = v

        # Lenient load: skip mismatched layers (e.g. classifier head)
        model_dict = self._model.state_dict()
        compatible = {
            k: v
            for k, v in cleaned.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        model_dict.update(compatible)
        self._model.load_state_dict(model_dict)

    @staticmethod
    def _resolve_weights(weights: str) -> Path:
        """Download weights if needed and return local path."""
        if weights not in _WEIGHTS_REGISTRY:
            available = ", ".join(sorted(_WEIGHTS_REGISTRY.keys()))
            raise ValueError(f"Unknown weights: {weights!r}. Available: {available}")

        from trackers.utils.downloader import _download_file

        entry = _WEIGHTS_REGISTRY[weights]
        dest = _CACHE_DIR / Path(entry["url"]).name
        md5 = entry["md5"] or None

        _download_file(entry["url"], dest, md5=md5)
        return dest
