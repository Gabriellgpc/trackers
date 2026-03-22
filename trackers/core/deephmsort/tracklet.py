# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from trackers.utils.state_representations import (
    BaseStateEstimator,
    XYXYStateEstimator,
)


class DeepHMSORTTracklet:
    """Per-track state for the Deep HM-SORT tracker.

    Manages Kalman filter state and an EMA-smoothed appearance embedding.

    Attributes:
        age: Total number of frames since the tracklet was created.
        kalman_filter: Kalman filter state estimator for motion.
        tracker_id: Assigned track ID, ``-1`` until maturity.
        time_since_update: Consecutive frames without an observation.
        number_of_successful_consecutive_updates: Consecutive hits.
        last_observation: Last observed bounding box ``[x1, y1, x2, y2]``.
        appearance_embedding: EMA-smoothed embedding vector, or ``None``.
    """

    count_id: int = 0

    def __init__(
        self,
        initial_bbox: NDArray[np.float32],
        state_estimator_class: type[BaseStateEstimator] = XYXYStateEstimator,
        embedding: NDArray[np.float32] | None = None,
        ema_alpha: float = 0.9,
    ) -> None:
        self.kalman_filter: BaseStateEstimator = state_estimator_class(initial_bbox)
        self.last_observation: NDArray[np.float32] = initial_bbox.copy()
        self.appearance_embedding: NDArray[np.float32] | None = (
            embedding.copy() if embedding is not None else None
        )
        self.ema_alpha = ema_alpha

        self.tracker_id: int = -1
        self.age: int = 0
        self.time_since_update: int = 0
        self.number_of_successful_consecutive_updates: int = 1

    @classmethod
    def get_next_tracker_id(cls) -> int:
        """Return the next unique tracker ID and increment the counter."""
        next_id = cls.count_id
        cls.count_id += 1
        return next_id

    def predict(self) -> NDArray[np.float32]:
        """Run Kalman prediction step.

        Returns:
            Predicted bounding box ``[x1, y1, x2, y2]``.
        """
        self.kalman_filter.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.number_of_successful_consecutive_updates = 0
        self.time_since_update += 1
        return self.kalman_filter.state_to_bbox()

    def update(
        self,
        bbox: NDArray[np.float32] | None,
        embedding: NDArray[np.float32] | None = None,
    ) -> None:
        """Update the tracklet with an observation.

        Args:
            bbox: Observed bounding box ``[x1, y1, x2, y2]``, or ``None``
                if the track was not matched this frame.
            embedding: L2-normalized appearance embedding, or ``None``.
        """
        if bbox is not None:
            self.kalman_filter.update(bbox)
            self.last_observation = bbox.copy()
            self.time_since_update = 0
            self.number_of_successful_consecutive_updates += 1

            if embedding is not None:
                self._update_appearance(embedding)
        else:
            self.kalman_filter.update(None)

    def _update_appearance(self, embedding: NDArray[np.float32]) -> None:
        """EMA-update the appearance embedding and re-normalize."""
        if self.appearance_embedding is None:
            self.appearance_embedding = embedding.copy()
        else:
            self.appearance_embedding = (
                self.ema_alpha * self.appearance_embedding
                + (1.0 - self.ema_alpha) * embedding
            )
            norm = np.linalg.norm(self.appearance_embedding)
            if norm > 1e-6:
                self.appearance_embedding /= norm

    def get_state_bbox(self) -> NDArray[np.float32]:
        """Return the current bounding box from the Kalman filter state."""
        return self.kalman_filter.state_to_bbox()

    def resolve_tracker_id(
        self,
        minimum_consecutive_frames: int,
        frame_count: int,
    ) -> int:
        """Assign a persistent tracker ID once the track is mature.

        A track becomes mature after accumulating
        ``minimum_consecutive_frames`` consecutive successful updates.
        During the first ``minimum_consecutive_frames`` frames of the
        video, tracks are assigned IDs immediately if they have been
        observed in the current frame.

        Args:
            minimum_consecutive_frames: Required consecutive hits.
            frame_count: Current video frame index.

        Returns:
            The assigned tracker ID, or ``-1`` if immature.
        """
        is_mature = (
            self.number_of_successful_consecutive_updates >= minimum_consecutive_frames
        )

        if frame_count <= minimum_consecutive_frames:
            if self.time_since_update == 0 and self.tracker_id == -1:
                self.tracker_id = self.get_next_tracker_id()
        elif is_mature and self.tracker_id == -1:
            self.tracker_id = self.get_next_tracker_id()

        if self.time_since_update > 0:
            return -1

        return self.tracker_id
