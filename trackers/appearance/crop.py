# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import supervision as sv
from numpy.typing import NDArray


def crop_detections(
    frame: NDArray[np.uint8],
    detections: sv.Detections,
) -> list[NDArray[np.uint8]]:
    """Crop bounding box regions from a video frame.

    Bounding boxes are clipped to frame boundaries before cropping.
    Empty detections return an empty list.

    Args:
        frame: Full video frame with shape ``(H, W, 3)`` in BGR format.
        detections: Detections whose ``xyxy`` boxes define crop regions.

    Returns:
        List of cropped BGR images, one per detection.
    """
    if len(detections) == 0:
        return []

    h, w = frame.shape[:2]
    crops: list[NDArray[np.uint8]] = []

    for x1, y1, x2, y2 in detections.xyxy:
        x1_i = max(0, int(x1))
        y1_i = max(0, int(y1))
        x2_i = min(w, int(x2))
        y2_i = min(h, int(y2))

        if x2_i <= x1_i or y2_i <= y1_i:
            crops.append(np.zeros((1, 1, 3), dtype=np.uint8))
        else:
            crops.append(frame[y1_i:y2_i, x1_i:x2_i])

    return crops
