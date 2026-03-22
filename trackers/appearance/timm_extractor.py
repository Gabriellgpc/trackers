# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TimmExtractor:
    """Appearance extractor using any timm model as backbone.

    Wraps a ``timm`` feature-extraction model to produce L2-normalized
    embeddings from BGR image crops. Supports 1000+ architectures
    (MobileNet, EfficientNet, ResNet, ConvNeXt, etc.).

    Requires: ``pip install 'trackers[appearance]'``

    Args:
        model_name: ``str`` specifying any timm model name (e.g.
            ``"mobilenetv3_small_100"``, ``"efficientnet_b0"``).
            See `timm.list_models()` for the full list.
            Default: ``"mobilenetv3_small_100"``.
        device: ``str`` specifying PyTorch device (``"cuda"``,
            ``"cpu"``, ``"mps"``). If ``None``, auto-detected.
            Default: ``None``.
        image_size: ``tuple`` of ``(height, width)`` for input
            resizing. Default: ``(256, 128)``.
        batch_size: ``int`` specifying maximum crops per forward pass.
            Default: ``32``.

    Raises:
        ImportError: If ``timm`` or ``torch`` is not installed.
    """

    def __init__(
        self,
        model_name: str = "mobilenetv3_small_100",
        device: str | None = None,
        image_size: tuple[int, int] = (256, 128),
        batch_size: int = 32,
    ) -> None:
        try:
            import timm
            import torch
        except ImportError as exc:
            raise ImportError(
                "timm and torch are required for TimmExtractor. "
                "Install with: pip install 'trackers[appearance]'"
            ) from exc

        self.batch_size = batch_size
        self.image_size = image_size

        if device is None:
            from trackers.utils.device import _best_device

            self._device = _best_device()
        else:
            self._device = torch.device(device)

        self._model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self._model.to(self._device)
        self._model.eval()

    def extract(self, crops: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Extract L2-normalized embeddings from BGR image crops.

        Args:
            crops: List of BGR image crops with shape ``(H, W, 3)``.

        Returns:
            L2-normalized embedding array of shape
            ``(len(crops), embedding_dim)``.
        """
        import torch

        if len(crops) == 0:
            return np.empty((0, 0), dtype=np.float32)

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

    def _preprocess(self, crops: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Resize, normalize, and batch crops into NCHW float32 array."""
        h, w = self.image_size
        batch = np.empty((len(crops), 3, h, w), dtype=np.float32)

        for i, crop in enumerate(crops):
            img = cv2.resize(crop, (w, h))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_f = img.astype(np.float32) / 255.0
            img_f = (img_f - _IMAGENET_MEAN) / _IMAGENET_STD
            batch[i] = img_f.transpose(2, 0, 1)

        return batch
