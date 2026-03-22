# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import supervision as sv
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from trackers.core.base import BaseTracker
from trackers.core.deephmsort.tracklet import DeepHMSORTTracklet
from trackers.core.deephmsort.utils import (
    compute_cosine_distance_matrix,
    compute_eiou_matrix,
    harmonic_mean_cost,
)

if TYPE_CHECKING:
    from trackers.appearance.protocol import AppearanceExtractor


class DeepHMSORTTracker(BaseTracker):
    """Deep HM-SORT: multi-object tracking with Harmonic Mean fusion.

    Fuses Expansion IoU (motion) and cosine similarity (appearance) via
    their harmonic mean, which requires **both** cues to agree for a
    valid match. Two rounds of Hungarian matching with progressively
    expanded bounding boxes handle occlusion and erratic motion.

    When no appearance embeddings are available (neither via
    ``detections.data["embeddings"]`` nor an ``appearance_model``),
    the tracker falls back to EIoU-only matching.

    Reference: *Deep HM-SORT: Enhancing Multi-Object Tracking in Sports
    with Deep Features, Harmonic Mean, and Expansion IOU*
    (Gran-Henriksen et al., 2024, arXiv:2406.12081).

    **Strengths:**

    - Harmonic mean fusion suppresses false matches when one cue
      disagrees, making it robust in crowded sports scenes with
      similarly-uniformed players.
    - Expansion IoU handles erratic, non-linear motion better than
      standard IoU.
    - Indefinite tracklet retention (configurable) enables
      re-identification after long occlusions.

    **Limitations:**

    - Performance depends on the quality of the appearance model.
    - Indefinite retention increases memory usage over time; set
      ``lost_track_buffer`` to a finite value for long videos.

    Args:
        lost_track_buffer: `int` specifying number of frames to buffer
            when a track is lost. Set to a very large value for
            indefinite retention (sports scenarios).
        frame_rate: `float` specifying video frame rate for buffer
            scaling.
        minimum_consecutive_frames: `int` specifying consecutive
            successful updates before a track is assigned an ID.
        detection_score_threshold: `float` specifying minimum detection
            confidence to process.
        high_conf_det_threshold: `float` specifying confidence above
            which a detection can spawn a new track.
        expansion_factor: `float` specifying initial EIoU bounding box
            expansion factor for stage-1 association.
        expansion_increment: `float` specifying additional expansion for
            stage-2 association.
        eiou_cost_ceiling: `float` specifying maximum EIoU cost for a
            valid association.
        appearance_cost_ceiling: `float` specifying maximum cosine cost
            for a valid association.
        ema_alpha: `float` specifying EMA decay for appearance embedding
            updates. Higher values weight history more.
        appearance_model: Optional ``AppearanceExtractor`` instance for
            extracting embeddings from frame crops. If ``None``,
            embeddings must be provided via
            ``detections.data["embeddings"]`` or the tracker operates
            in motion-only mode.
    """

    tracker_id = "deephmsort"

    def __init__(
        self,
        lost_track_buffer: int = 999999,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 3,
        detection_score_threshold: float = 0.4,
        high_conf_det_threshold: float = 0.6,
        expansion_factor: float = 0.3,
        expansion_increment: float = 0.3,
        eiou_cost_ceiling: float = 0.8,
        appearance_cost_ceiling: float = 0.3,
        ema_alpha: float = 0.9,
        appearance_model: AppearanceExtractor | None = None,
    ) -> None:
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.detection_score_threshold = detection_score_threshold
        self.high_conf_det_threshold = high_conf_det_threshold
        self.expansion_factor = expansion_factor
        self.expansion_increment = expansion_increment
        self.eiou_cost_ceiling = eiou_cost_ceiling
        self.appearance_cost_ceiling = appearance_cost_ceiling
        self.ema_alpha = ema_alpha
        self.appearance_model = appearance_model

        self.maximum_frames_without_update = int(frame_rate / 30.0 * lost_track_buffer)

        self.tracks: list[DeepHMSORTTracklet] = []
        self.frame_count: int = 0

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Process detections and assign track IDs.

        If ``detections.data`` contains key ``"embeddings"``
        (``np.ndarray`` of shape ``(N, D)``), those are used for
        appearance matching. Otherwise the tracker uses EIoU-only
        matching.

        Args:
            detections: Current frame detections.

        Returns:
            Detections with ``tracker_id`` assigned. Immature tracks
            receive ``tracker_id = -1``.
        """
        self.frame_count += 1

        if len(detections) == 0 and len(self.tracks) == 0:
            return self._empty_result()

        # Filter by confidence
        if detections.confidence is not None and len(detections) > 0:
            keep = detections.confidence >= self.detection_score_threshold
            detections = detections[keep]  # type: ignore[assignment]

        if len(detections) == 0:
            self._predict_and_miss_all()
            self._prune_expired_tracklets()
            return self._empty_result()

        det_boxes = detections.xyxy.astype(np.float32)
        det_confidences = (
            detections.confidence
            if detections.confidence is not None
            else np.ones(len(detections), dtype=np.float32)
        )
        det_embeddings = self._get_embeddings(detections)

        # Predict all existing tracks
        predicted_boxes = self._predict_all()

        out_det_indices: list[int] = []
        out_tracker_ids: list[int] = []

        unmatched_track_indices = set(range(len(self.tracks)))
        unmatched_det_indices = set(range(len(detections)))

        # Stage 1: association with expansion_factor
        if len(self.tracks) > 0 and len(detections) > 0:
            matched, um_tracks, um_dets = self._associate(
                predicted_boxes,
                det_boxes,
                det_embeddings,
                list(unmatched_track_indices),
                list(unmatched_det_indices),
                self.expansion_factor,
            )

            for track_idx, det_idx in matched:
                emb = det_embeddings[det_idx] if det_embeddings is not None else None
                self.tracks[track_idx].update(det_boxes[det_idx], emb)
                tid = self.tracks[track_idx].resolve_tracker_id(
                    self.minimum_consecutive_frames, self.frame_count
                )
                out_det_indices.append(det_idx)
                out_tracker_ids.append(tid)

            unmatched_track_indices = set(um_tracks)
            unmatched_det_indices = set(um_dets)

        # Stage 2: association with expansion_factor + expansion_increment
        if unmatched_track_indices and unmatched_det_indices:
            matched_s2, um_tracks_s2, um_dets_s2 = self._associate(
                predicted_boxes,
                det_boxes,
                det_embeddings,
                sorted(unmatched_track_indices),
                sorted(unmatched_det_indices),
                self.expansion_factor + self.expansion_increment,
            )

            for track_idx, det_idx in matched_s2:
                emb = det_embeddings[det_idx] if det_embeddings is not None else None
                self.tracks[track_idx].update(det_boxes[det_idx], emb)
                tid = self.tracks[track_idx].resolve_tracker_id(
                    self.minimum_consecutive_frames, self.frame_count
                )
                out_det_indices.append(det_idx)
                out_tracker_ids.append(tid)

            unmatched_track_indices = set(um_tracks_s2)
            unmatched_det_indices = set(um_dets_s2)

        # Miss unmatched tracks
        for track_idx in unmatched_track_indices:
            self.tracks[track_idx].update(None)

        # Spawn new tracklets from unmatched high-confidence detections
        for det_idx in sorted(unmatched_det_indices):
            if det_confidences[det_idx] >= self.high_conf_det_threshold:
                emb = det_embeddings[det_idx] if det_embeddings is not None else None
                tracklet = DeepHMSORTTracklet(
                    initial_bbox=det_boxes[det_idx],
                    embedding=emb,
                    ema_alpha=self.ema_alpha,
                )
                self.tracks.append(tracklet)
                tid = tracklet.resolve_tracker_id(
                    self.minimum_consecutive_frames, self.frame_count
                )
                out_det_indices.append(det_idx)
                out_tracker_ids.append(tid)

        self._prune_expired_tracklets()

        if out_det_indices:
            result = detections[out_det_indices]  # type: ignore[assignment]
            result.tracker_id = np.array(out_tracker_ids, dtype=int)  # type: ignore[union-attr]
            return result  # type: ignore[return-value]

        return self._empty_result()

    def update_with_frame(
        self,
        detections: sv.Detections,
        frame: NDArray[np.uint8],
    ) -> sv.Detections:
        """Process detections with frame-based appearance extraction.

        Convenience method that crops detections from the frame, extracts
        embeddings using the configured appearance model, and delegates
        to :meth:`update`.

        Args:
            detections: Current frame detections.
            frame: Current video frame ``(H, W, 3)`` in BGR format.

        Returns:
            Detections with ``tracker_id`` assigned.

        Raises:
            RuntimeError: If no ``appearance_model`` was configured.
        """
        if self.appearance_model is None:
            raise RuntimeError(
                "update_with_frame() requires an appearance_model. "
                "Pass one to DeepHMSORTTracker(..., appearance_model=extractor)."
            )

        if len(detections) > 0:
            from trackers.appearance.crop import crop_detections

            crops = crop_detections(frame, detections)
            embeddings = self.appearance_model.extract(crops)  # type: ignore[arg-type]

            if detections.data is None:
                detections.data = {}
            detections.data["embeddings"] = embeddings

        return self.update(detections)

    def reset(self) -> None:
        """Clear all tracking state."""
        self.tracks = []
        self.frame_count = 0
        DeepHMSORTTracklet.count_id = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _associate(
        self,
        predicted_boxes: NDArray[np.float32],
        det_boxes: NDArray[np.float32],
        det_embeddings: NDArray[np.float32] | None,
        track_indices: list[int],
        det_indices: list[int],
        expansion: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Run Hungarian matching on a subset of tracks and detections.

        Returns matched pairs as ``(track_index, det_index)`` in the
        original (global) index space, plus lists of unmatched indices.
        """
        sub_predicted = predicted_boxes[track_indices]
        sub_det_boxes = det_boxes[det_indices]
        sub_embeddings = (
            det_embeddings[det_indices] if det_embeddings is not None else None
        )
        sub_track_embeddings = self._collect_track_embeddings(track_indices)

        matched_local, um_t_local, um_d_local = self._solve_assignment(
            sub_predicted,
            sub_det_boxes,
            sub_track_embeddings,
            sub_embeddings,
            expansion,
        )

        matched = [(track_indices[t], det_indices[d]) for t, d in matched_local]
        um_tracks = [track_indices[t] for t in um_t_local]
        um_dets = [det_indices[d] for d in um_d_local]
        return matched, um_tracks, um_dets

    def _solve_assignment(
        self,
        track_boxes: NDArray[np.float32],
        det_boxes: NDArray[np.float32],
        track_embeddings: NDArray[np.float32] | None,
        det_embeddings: NDArray[np.float32] | None,
        expansion: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Build cost matrix and solve the linear assignment problem."""
        n_tracks = len(track_boxes)
        n_dets = len(det_boxes)

        if n_tracks == 0 or n_dets == 0:
            return [], list(range(n_tracks)), list(range(n_dets))

        eiou_matrix = compute_eiou_matrix(track_boxes, det_boxes, expansion)
        eiou_cost = (1.0 - eiou_matrix).astype(np.float32)

        use_appearance = det_embeddings is not None and track_embeddings is not None

        if use_appearance:
            cosine_cost = compute_cosine_distance_matrix(
                track_embeddings,  # type: ignore[arg-type]
                det_embeddings,  # type: ignore[arg-type]
            )
            cost = harmonic_mean_cost(
                eiou_cost,
                cosine_cost,
                self.eiou_cost_ceiling,
                self.appearance_cost_ceiling,
            )
        else:
            cost = eiou_cost.copy()
            cost[cost > self.eiou_cost_ceiling] = 1.0

        row_indices, col_indices = linear_sum_assignment(cost)

        matched: list[tuple[int, int]] = []
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()

        for row, col in zip(row_indices, col_indices):
            if cost[row, col] < 1.0:
                matched.append((row, col))
                matched_rows.add(row)
                matched_cols.add(col)

        unmatched_tracks = [i for i in range(n_tracks) if i not in matched_rows]
        unmatched_dets = [i for i in range(n_dets) if i not in matched_cols]

        return matched, unmatched_tracks, unmatched_dets

    def _collect_track_embeddings(
        self, track_indices: list[int]
    ) -> NDArray[np.float32] | None:
        """Collect appearance embeddings for the specified tracks.

        Returns ``None`` if none of the tracks have embeddings. Tracks
        without an embedding get a zero vector as placeholder.
        """
        if not track_indices:
            return None

        dim = 0
        has_any = False
        for idx in track_indices:
            emb = self.tracks[idx].appearance_embedding
            if emb is not None:
                dim = emb.shape[0]
                has_any = True
                break

        if not has_any:
            return None

        embeddings = np.zeros((len(track_indices), dim), dtype=np.float32)
        for i, idx in enumerate(track_indices):
            emb = self.tracks[idx].appearance_embedding
            if emb is not None:
                embeddings[i] = emb

        return embeddings

    def _get_embeddings(self, detections: sv.Detections) -> NDArray[np.float32] | None:
        """Extract embeddings from detections data dict."""
        if detections.data and "embeddings" in detections.data:
            emb = detections.data["embeddings"]
            return np.asarray(emb, dtype=np.float32)
        return None

    def _predict_all(self) -> NDArray[np.float32]:
        """Predict all tracks and return stacked bounding boxes."""
        if len(self.tracks) == 0:
            return np.empty((0, 4), dtype=np.float32)
        return np.array([t.predict() for t in self.tracks], dtype=np.float32)

    def _predict_and_miss_all(self) -> None:
        """Predict and mark all tracks as unmatched."""
        for track in self.tracks:
            track.predict()
            track.update(None)

    def _prune_expired_tracklets(self) -> None:
        """Remove tracklets that have exceeded the lost track buffer."""
        self.tracks = [
            t
            for t in self.tracks
            if t.time_since_update <= self.maximum_frames_without_update
        ]

    @staticmethod
    def _empty_result() -> sv.Detections:
        """Return an empty Detections object with tracker_id set."""
        result = sv.Detections.empty()
        result.tracker_id = np.array([], dtype=int)
        return result
