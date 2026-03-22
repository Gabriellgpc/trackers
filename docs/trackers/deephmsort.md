---
comments: true
---

# Deep HM-SORT

## Overview

Deep HM-SORT fuses motion and appearance cues using the **harmonic mean**
of Expansion IoU distance and cosine embedding distance. The harmonic mean
skews toward the smaller of two values, so **both** cues must agree for a
match to be accepted — making the tracker robust in crowded sports scenes
where players wear similar uniforms.

Key features:

- **Expansion IoU (EIoU):** Bounding boxes are expanded before computing
  IoU. Two rounds of Hungarian matching with progressively expanded boxes
  handle erratic, non-linear motion.
- **Harmonic Mean fusion:** `H = 2 / (1/d_EIoU + 1/d_cos)`. If either
  cost is high, the fused cost is high.
- **EMA appearance update:** Track embeddings are smoothed with an
  exponential moving average to handle gradual appearance changes.
- **Configurable track retention:** Defaults to indefinite retention
  (ideal for sports with a fixed participant pool).

Reference: *Deep HM-SORT: Enhancing Multi-Object Tracking in Sports with
Deep Features, Harmonic Mean, and Expansion IOU*
(Gran-Henriksen et al., 2024,
[arXiv:2406.12081](https://arxiv.org/abs/2406.12081)).

## Comparison

Results reported by the authors on **SportsMOT test set**:

|    Tracker    | HOTA | IDF1 | MOTA | IDsw |
| :-----------: | :--: | :--: | :--: | :--: |
|    OC-SORT    | 73.7 | 74.0 |  —   | 2728 |
|   Deep-EIoU   | 77.2 | 79.8 | 96.3 | 2659 |
| **Deep HM-SORT** | **80.1** | **85.2** | **96.6** | **1703** |

## Run on video (motion-only mode)

Deep HM-SORT works without an appearance model, using EIoU-only matching:

=== "Video"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import DeepHMSORTTracker

    tracker = DeepHMSORTTracker()
    model = RFDETRMedium()

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    video_capture = cv2.VideoCapture("<SOURCE_VIDEO_PATH>")
    if not video_capture.isOpened():
        raise RuntimeError("Failed to open video source")

    while True:
        success, frame_bgr = video_capture.read()
        if not success:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = model.predict(frame_rgb)
        detections = tracker.update(detections)

        annotated_frame = box_annotator.annotate(frame_bgr, detections)
        annotated_frame = label_annotator.annotate(
            annotated_frame, detections, labels=detections.tracker_id
        )

        cv2.imshow("RF-DETR + Deep HM-SORT", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

## Run with appearance model

Use `update_with_frame()` with the built-in timm extractor (supports
1000+ architectures) or any custom model that satisfies the
`AppearanceExtractor` protocol:

=== "OSNet (paper default)"

    ```python
    from trackers import DeepHMSORTTracker
    from trackers.appearance.osnet import OSNetExtractor

    # OSNet x1.0 — reproduces the paper's setup (512-dim embeddings)
    # Use weights="sportsmot" for the Deep-EIoU fine-tuned model
    extractor = OSNetExtractor(weights="imagenet")
    tracker = DeepHMSORTTracker(appearance_model=extractor)

    # In your frame loop:
    detections = model.predict(frame_rgb)
    tracked = tracker.update_with_frame(detections, frame_bgr)
    ```

=== "Any timm model"

    ```python
    from trackers import DeepHMSORTTracker
    from trackers.appearance.timm_extractor import TimmExtractor

    # 1000+ architectures — MobileNet, EfficientNet, ResNet, etc.
    extractor = TimmExtractor(model_name="mobilenetv3_small_100")
    tracker = DeepHMSORTTracker(appearance_model=extractor)

    # In your frame loop:
    detections = model.predict(frame_rgb)
    tracked = tracker.update_with_frame(detections, frame_bgr)
    ```

=== "Custom model"

    ```python
    import numpy as np
    from trackers import DeepHMSORTTracker

    class MyExtractor:
        """Any class with an `extract` method works."""

        def extract(self, crops: list[np.ndarray]) -> np.ndarray:
            # Your model here — return (N, D) L2-normalized embeddings
            ...

    tracker = DeepHMSORTTracker(appearance_model=MyExtractor())
    ```

=== "Pre-computed embeddings"

    ```python
    import supervision as sv
    from trackers import DeepHMSORTTracker

    tracker = DeepHMSORTTracker()

    # Attach embeddings to detections before calling update()
    detections.data["embeddings"] = my_embedding_model(crops)
    tracked = tracker.update(detections)
    ```
