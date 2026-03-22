# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class AppearanceExtractor(Protocol):
    """Protocol for pluggable appearance feature extraction backends.

    Any class that implements the ``extract`` method with the correct
    signature satisfies this protocol — no inheritance required.

    The interface is framework-agnostic: inputs are plain NumPy arrays
    (BGR image crops) and outputs are NumPy embedding arrays.

    Examples:
        >>> class DummyExtractor:
        ...     def extract(self, crops: list[np.ndarray]) -> np.ndarray:
        ...         n = len(crops)
        ...         emb = np.random.randn(n, 128).astype(np.float32)
        ...         return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6)
        >>> isinstance(DummyExtractor(), AppearanceExtractor)
        True
    """

    def extract(self, crops: list[NDArray[np.float32]]) -> NDArray[np.float32]:
        """Extract appearance embeddings from image crops.

        Args:
            crops: List of BGR image crops, each with shape ``(H, W, 3)``.
                Crops may have different sizes; the implementation is
                responsible for resizing as needed.

        Returns:
            L2-normalized embedding array of shape ``(len(crops), D)``
            where ``D`` is the embedding dimension.
        """
        ...
