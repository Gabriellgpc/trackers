# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from trackers.appearance.protocol import AppearanceExtractor
from trackers.core.deephmsort.tracker import DeepHMSORTTracker
from trackers.core.deephmsort.tracklet import DeepHMSORTTracklet
from trackers.core.deephmsort.utils import (
    compute_cosine_distance_matrix,
    compute_eiou_matrix,
    expand_boxes,
    harmonic_mean_cost,
)


class TestExpandBoxes:
    def test_zero_expansion_is_identity(self) -> None:
        boxes = np.array([[10, 10, 20, 20]], dtype=np.float32)
        result = expand_boxes(boxes, 0.0)
        np.testing.assert_allclose(result, boxes)

    def test_expansion_increases_size(self) -> None:
        boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
        result = expand_boxes(boxes, 0.5)
        # center = (5, 5), w=10, h=10
        # w_exp = 10 * (1 + 2*0.5) = 20, h_exp = 20
        # x1 = 5 - 10 = -5, y1 = -5, x2 = 15, y2 = 15
        expected = np.array([[-5, -5, 15, 15]], dtype=np.float32)
        np.testing.assert_allclose(result, expected)

    def test_empty_boxes(self) -> None:
        boxes = np.empty((0, 4), dtype=np.float32)
        result = expand_boxes(boxes, 0.3)
        assert result.shape == (0, 4)

    def test_multiple_boxes(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [100, 100, 200, 200]], dtype=np.float32)
        result = expand_boxes(boxes, 0.3)
        assert result.shape == (2, 4)
        # All boxes should be larger
        widths_orig = boxes[:, 2] - boxes[:, 0]
        widths_exp = result[:, 2] - result[:, 0]
        assert np.all(widths_exp > widths_orig)


class TestEIoUMatrix:
    def test_identical_boxes_with_expansion(self) -> None:
        boxes = np.array([[10, 10, 20, 20]], dtype=np.float32)
        result = compute_eiou_matrix(boxes, boxes, 0.3)
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(1.0, abs=1e-5)

    def test_distant_boxes(self) -> None:
        tracks = np.array([[0, 0, 10, 10]], dtype=np.float32)
        dets = np.array([[1000, 1000, 1010, 1010]], dtype=np.float32)
        result = compute_eiou_matrix(tracks, dets, 0.3)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-5)

    def test_empty_input(self) -> None:
        tracks = np.empty((0, 4), dtype=np.float32)
        dets = np.array([[10, 10, 20, 20]], dtype=np.float32)
        result = compute_eiou_matrix(tracks, dets, 0.3)
        assert result.shape == (0, 1)


class TestCosineDistanceMatrix:
    def test_identical_embeddings(self) -> None:
        emb = np.array([[1, 0, 0]], dtype=np.float32)
        result = compute_cosine_distance_matrix(emb, emb)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-5)

    def test_orthogonal_embeddings(self) -> None:
        a = np.array([[1, 0]], dtype=np.float32)
        b = np.array([[0, 1]], dtype=np.float32)
        result = compute_cosine_distance_matrix(a, b)
        assert result[0, 0] == pytest.approx(1.0, abs=1e-5)

    def test_opposite_embeddings(self) -> None:
        a = np.array([[1, 0]], dtype=np.float32)
        b = np.array([[-1, 0]], dtype=np.float32)
        result = compute_cosine_distance_matrix(a, b)
        assert result[0, 0] == pytest.approx(2.0, abs=1e-5)


class TestHarmonicMeanCost:
    def test_both_costs_low(self) -> None:
        d_eiou = np.array([[0.1]], dtype=np.float32)
        d_cos = np.array([[0.1]], dtype=np.float32)
        result = harmonic_mean_cost(d_eiou, d_cos)
        # H(0.1, 0.1) ≈ 0.1
        assert result[0, 0] < 0.2

    def test_one_cost_high_raises_total(self) -> None:
        d_eiou = np.array([[0.1]], dtype=np.float32)
        d_cos = np.array([[0.1]], dtype=np.float32)
        low_cost = harmonic_mean_cost(d_eiou, d_cos)

        d_eiou_high = np.array([[0.7]], dtype=np.float32)
        high_cost = harmonic_mean_cost(d_eiou_high, d_cos)

        assert high_cost[0, 0] > low_cost[0, 0]

    def test_ceiling_gating(self) -> None:
        d_eiou = np.array([[0.9]], dtype=np.float32)
        d_cos = np.array([[0.1]], dtype=np.float32)
        result = harmonic_mean_cost(d_eiou, d_cos, eiou_ceiling=0.8)
        assert result[0, 0] == pytest.approx(1.0)

    def test_cosine_ceiling_gating(self) -> None:
        d_eiou = np.array([[0.1]], dtype=np.float32)
        d_cos = np.array([[0.5]], dtype=np.float32)
        result = harmonic_mean_cost(d_eiou, d_cos, cosine_ceiling=0.3)
        assert result[0, 0] == pytest.approx(1.0)


class TestDeepHMSORTTracklet:
    def test_ema_embedding_update(self) -> None:
        bbox = np.array([0, 0, 10, 10], dtype=np.float32)
        emb1 = np.array([1, 0, 0], dtype=np.float32)
        tracklet = DeepHMSORTTracklet(bbox, embedding=emb1, ema_alpha=0.5)
        assert tracklet.appearance_embedding is not None
        np.testing.assert_allclose(tracklet.appearance_embedding, emb1)

        emb2 = np.array([0, 1, 0], dtype=np.float32)
        tracklet.update(bbox, embedding=emb2)

        # EMA: 0.5 * [1,0,0] + 0.5 * [0,1,0] = [0.5, 0.5, 0]
        # After L2 norm: [0.707, 0.707, 0]
        assert tracklet.appearance_embedding is not None
        expected = np.array([0.5, 0.5, 0], dtype=np.float32)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(tracklet.appearance_embedding, expected, atol=1e-5)

    def test_no_embedding_stays_none(self) -> None:
        bbox = np.array([0, 0, 10, 10], dtype=np.float32)
        tracklet = DeepHMSORTTracklet(bbox)
        assert tracklet.appearance_embedding is None
        tracklet.update(bbox)
        assert tracklet.appearance_embedding is None

    def test_predict_increments_age(self) -> None:
        bbox = np.array([0, 0, 10, 10], dtype=np.float32)
        tracklet = DeepHMSORTTracklet(bbox)
        assert tracklet.age == 0
        tracklet.predict()
        assert tracklet.age == 1
        assert tracklet.time_since_update == 1

    def test_id_counter_reset(self) -> None:
        DeepHMSORTTracklet.count_id = 0
        assert DeepHMSORTTracklet.get_next_tracker_id() == 0
        assert DeepHMSORTTracklet.get_next_tracker_id() == 1
        DeepHMSORTTracklet.count_id = 0


class TestDeepHMSORTTracker:
    def setup_method(self) -> None:
        DeepHMSORTTracklet.count_id = 0

    def test_empty_detections(self) -> None:
        tracker = DeepHMSORTTracker()
        result = tracker.update(sv.Detections.empty())
        assert len(result) == 0
        assert result.tracker_id is not None
        assert len(result.tracker_id) == 0

    def test_motion_only_mode(self) -> None:
        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=1,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
        )
        boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
        detections = sv.Detections(
            xyxy=boxes,
            confidence=np.array([0.9], dtype=np.float32),
        )

        result = tracker.update(detections)
        assert len(result) == 1

    def test_with_embeddings(self) -> None:
        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=1,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
        )

        boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
        emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        detections = sv.Detections(
            xyxy=boxes,
            confidence=np.array([0.9], dtype=np.float32),
            data={"embeddings": emb},
        )

        result = tracker.update(detections)
        assert len(result) == 1
        assert tracker.tracks[0].appearance_embedding is not None

    def test_track_id_assignment(self) -> None:
        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=2,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
        )

        boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
        detections = sv.Detections(
            xyxy=boxes,
            confidence=np.array([0.9], dtype=np.float32),
        )

        # First few frames: might be immature
        for _ in range(3):
            result = tracker.update(detections)

        # After enough frames, should have a real ID
        mature = result[result.tracker_id != -1]
        assert len(mature) > 0

    def test_reset_clears_state(self) -> None:
        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=1,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
        )

        boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
        detections = sv.Detections(
            xyxy=boxes,
            confidence=np.array([0.9], dtype=np.float32),
        )
        tracker.update(detections)
        assert len(tracker.tracks) > 0

        tracker.reset()
        assert len(tracker.tracks) == 0
        assert tracker.frame_count == 0

    def test_two_stage_association(self) -> None:
        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=1,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
            expansion_factor=0.1,
            expansion_increment=0.5,
        )

        # Frame 1: establish tracks
        boxes1 = np.array([[10, 10, 50, 50], [100, 100, 150, 150]], dtype=np.float32)
        det1 = sv.Detections(
            xyxy=boxes1,
            confidence=np.array([0.9, 0.9], dtype=np.float32),
        )
        tracker.update(det1)

        # Frame 2: slightly shifted
        boxes2 = np.array([[12, 12, 52, 52], [102, 102, 152, 152]], dtype=np.float32)
        det2 = sv.Detections(
            xyxy=boxes2,
            confidence=np.array([0.9, 0.9], dtype=np.float32),
        )
        result = tracker.update(det2)
        assert len(result) == 2


class TestAppearanceProtocol:
    def test_custom_class_satisfies_protocol(self) -> None:
        class MyExtractor:
            def extract(self, crops: list[np.ndarray]) -> np.ndarray:
                n = len(crops)
                return np.zeros((n, 128), dtype=np.float32)

        assert isinstance(MyExtractor(), AppearanceExtractor)

    def test_non_conforming_class_fails(self) -> None:
        class NotExtractor:
            def run(self, x: list[np.ndarray]) -> np.ndarray:
                return np.zeros((1, 128), dtype=np.float32)

        assert not isinstance(NotExtractor(), AppearanceExtractor)


class TestUpdateWithFrame:
    def test_raises_without_model(self) -> None:
        tracker = DeepHMSORTTracker()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
        )

        with pytest.raises(RuntimeError, match="appearance_model"):
            tracker.update_with_frame(detections, frame)

    def test_works_with_mock_extractor(self) -> None:
        class MockExtractor:
            def extract(self, crops: list[np.ndarray]) -> np.ndarray:
                n = len(crops)
                emb = np.random.randn(n, 64).astype(np.float32)
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                return emb / np.maximum(norms, 1e-6)

        tracker = DeepHMSORTTracker(
            minimum_consecutive_frames=1,
            detection_score_threshold=0.1,
            high_conf_det_threshold=0.1,
            appearance_model=MockExtractor(),
        )

        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
        )

        result = tracker.update_with_frame(detections, frame)
        assert len(result) == 1
        assert tracker.tracks[0].appearance_embedding is not None


class TestCropDetections:
    def test_crop_basic(self) -> None:
        from trackers.appearance.crop import crop_detections

        frame = np.ones((100, 100, 3), dtype=np.uint8) * 128
        detections = sv.Detections(xyxy=np.array([[10, 20, 50, 60]], dtype=np.float32))
        crops = crop_detections(frame, detections)
        assert len(crops) == 1
        assert crops[0].shape == (40, 40, 3)

    def test_crop_clipped_to_boundary(self) -> None:
        from trackers.appearance.crop import crop_detections

        frame = np.ones((50, 50, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[-10, -10, 60, 60]], dtype=np.float32)
        )
        crops = crop_detections(frame, detections)
        assert len(crops) == 1
        assert crops[0].shape == (50, 50, 3)

    def test_crop_empty_detections(self) -> None:
        from trackers.appearance.crop import crop_detections

        frame = np.ones((100, 100, 3), dtype=np.uint8)
        crops = crop_detections(frame, sv.Detections.empty())
        assert len(crops) == 0
