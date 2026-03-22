# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from trackers.appearance.crop import crop_detections
from trackers.appearance.protocol import AppearanceExtractor

__all__ = [
    "AppearanceExtractor",
    "crop_detections",
]
