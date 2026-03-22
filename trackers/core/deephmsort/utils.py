# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import supervision as sv
from numpy.typing import NDArray


def expand_boxes(
    boxes: NDArray[np.float32],
    expansion_factor: float,
) -> NDArray[np.float32]:
    """Expand bounding boxes symmetrically around their centers.

    Each box side is extended by ``expansion_factor`` times its
    corresponding dimension. An ``expansion_factor`` of 0.3 means each
    side grows by 30 %, so the total width/height increases by 60 %.

    Args:
        boxes: Bounding boxes ``(N, 4)`` in ``[x1, y1, x2, y2]`` format.
        expansion_factor: Fraction to expand each side.

    Returns:
        Expanded boxes ``(N, 4)`` in ``[x1, y1, x2, y2]`` format.

    Examples:
        >>> import numpy as np
        >>> boxes = np.array([[10, 10, 20, 20]], dtype=np.float32)
        >>> expand_boxes(boxes, 0.0)
        array([[10., 10., 20., 20.]], dtype=float32)
    """
    if len(boxes) == 0:
        return boxes.copy()

    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    w_exp = w * (1 + 2 * expansion_factor)
    h_exp = h * (1 + 2 * expansion_factor)

    expanded = np.empty_like(boxes)
    expanded[:, 0] = cx - w_exp / 2
    expanded[:, 1] = cy - h_exp / 2
    expanded[:, 2] = cx + w_exp / 2
    expanded[:, 3] = cy + h_exp / 2
    return expanded


def compute_eiou_matrix(
    track_boxes: NDArray[np.float32],
    detection_boxes: NDArray[np.float32],
    expansion_factor: float,
) -> NDArray[np.float32]:
    """Compute Expansion IoU between track and detection boxes.

    Both sets of boxes are expanded by ``expansion_factor`` before
    computing IoU.

    Args:
        track_boxes: Predicted track boxes ``(M, 4)`` in xyxy format.
        detection_boxes: Detection boxes ``(N, 4)`` in xyxy format.
        expansion_factor: EIoU expansion factor.

    Returns:
        EIoU matrix ``(M, N)`` with values in ``[0, 1]``.
    """
    if len(track_boxes) == 0 or len(detection_boxes) == 0:
        return np.zeros((len(track_boxes), len(detection_boxes)), dtype=np.float32)

    expanded_tracks = expand_boxes(track_boxes, expansion_factor)
    expanded_dets = expand_boxes(detection_boxes, expansion_factor)
    return sv.box_iou_batch(expanded_tracks, expanded_dets).astype(np.float32)


def compute_cosine_distance_matrix(
    track_embeddings: NDArray[np.float32],
    detection_embeddings: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Compute pairwise cosine distance between embeddings.

    Assumes inputs are L2-normalized. Cosine distance is
    ``1 - cosine_similarity``.

    Args:
        track_embeddings: Track embeddings ``(M, D)``, L2-normalized.
        detection_embeddings: Detection embeddings ``(N, D)``, L2-normalized.

    Returns:
        Distance matrix ``(M, N)`` with values in ``[0, 2]``.
    """
    similarity = track_embeddings @ detection_embeddings.T
    np.clip(similarity, -1.0, 1.0, out=similarity)
    return (1.0 - similarity).astype(np.float32)


def harmonic_mean_cost(
    eiou_cost: NDArray[np.float32],
    cosine_cost: NDArray[np.float32],
    eiou_ceiling: float = 0.8,
    cosine_ceiling: float = 0.3,
) -> NDArray[np.float32]:
    """Compute Harmonic Mean fusion of EIoU and cosine costs.

    ``H = 2 / (1/d_EIoU + 1/d_cos)``

    Entries where either cost exceeds its ceiling are set to ``1.0``
    (invalid match). The harmonic mean skews toward the smaller value,
    requiring **both** cues to agree for a low combined cost.

    Args:
        eiou_cost: EIoU distance matrix ``(M, N)``. ``d_EIoU = 1 - EIoU``.
        cosine_cost: Cosine distance matrix ``(M, N)``.
        eiou_ceiling: Maximum EIoU cost for a valid association.
        cosine_ceiling: Maximum cosine cost for a valid association.

    Returns:
        Fused cost matrix ``(M, N)``. Values in ``[0, 1]``. Lower is better.
    """
    eps = 1e-6
    gated = (eiou_cost > eiou_ceiling) | (cosine_cost > cosine_ceiling)

    inv_sum = 1.0 / (eiou_cost + eps) + 1.0 / (cosine_cost + eps)
    hm = 2.0 / (inv_sum + eps)

    result = hm.astype(np.float32)
    result[gated] = 1.0
    return result
