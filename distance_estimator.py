import math
from functools import cached_property

import cv2
import numpy as np

from distance_config import DEPTH_CALIBRATION_SCALE, DEPTH_MODEL_SIZE, MAX_DISTANCE_M


class DistanceEstimator:
    def __init__(self, model_size=DEPTH_MODEL_SIZE, scale=DEPTH_CALIBRATION_SCALE,
                 max_distance=MAX_DISTANCE_M):
        if model_size not in {"small", "base", "large"}:
            raise ValueError("Depth model size must be small, base, or large")
        self.model_id = f"depth-anything/Depth-Anything-V2-Metric-Outdoor-{model_size.title()}-hf"
        self.scale = scale
        self.max_distance = max_distance

    @cached_property
    def _backend(self):
        # Load only when the first eligible frame needs depth.
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = AutoImageProcessor.from_pretrained(self.model_id)
        model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(device).eval()
        return torch, device, processor, model

    def depth_map(self, frame_bgr):
        torch, device, processor, model = self._backend
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            predicted = model(**inputs).predicted_depth
            resized = torch.nn.functional.interpolate(
                predicted.unsqueeze(1), size=frame_bgr.shape[:2],
                mode="bicubic", align_corners=False,
            )
        return resized[0, 0].float().cpu().numpy()

    def distance(self, frame_bgr, box, mask=None, *, depth_map=None):
        height, width = frame_bgr.shape[:2]
        if box is None or len(box) != 4 or not all(math.isfinite(value) for value in box):
            return None
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            return None
        x1, x2 = max(0, math.floor(x1)), min(width, math.ceil(x2))
        y1, y2 = max(0, math.floor(y1)), min(height, math.ceil(y2))
        if x2 <= x1 or y2 <= y1:
            return None

        if depth_map is None:
            depth_map = self.depth_map(frame_bgr)
        if mask is not None:
            mask = np.asarray(mask, dtype=np.uint8)
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            values = depth_map[mask.astype(bool)]
        else:
            values = depth_map[(y1 + y2) // 2:y2, x1:x2]

        values = values[np.isfinite(values) & (values > 0)]
        if not values.size:
            return None
        distance_m = float(np.median(values)) * self.scale
        return distance_m if 0 < distance_m <= self.max_distance else None
