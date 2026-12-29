import argparse
import logging

import cv2
import requests

from distance_config import DEPTH_FRAME_INTERVAL
from distance_estimator import DistanceEstimator

FLASK_URL = "http://127.0.0.1:5000/detection"
CONFIDENCE_THRESHOLD = 0.60
logger = logging.getLogger(__name__)


class PotholeDetector:
    def __init__(self):
        from ultralytics import YOLO

        self.model = YOLO("pothole.pt")
        self.estimator = DistanceEstimator()

    def detect(self, frame, frame_number, *, sample_first=False):
        result = self.model.predict(
            source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False, retina_masks=True
        )[0]
        sampled = (frame_number - int(sample_first)) % DEPTH_FRAME_INTERVAL == 0
        depth = None
        if len(result.boxes) and sampled:
            try:
                depth = self.estimator.depth_map(frame)
            except Exception as error:
                logger.warning("Depth estimation failed on frame %s: %s", frame_number, error)

        detections = []
        for index, box in enumerate(result.boxes):
            bbox = [float(value) for value in box.xyxy[0].tolist()]
            distance_m = None
            if depth is not None:
                try:
                    mask = result.masks.data[index].cpu().numpy() if result.masks is not None else None
                    distance_m = self.estimator.distance(frame, bbox, mask, depth_map=depth)
                except Exception as error:
                    logger.warning("Could not measure pothole %s: %s", index + 1, error)
            detections.append({"confidence": float(box.conf[0]), "bbox": bbox, "distance_m": distance_m})
        return {
            "pothole_detected": bool(detections),
            "count": len(detections),
            "depth_sampled": sampled,
            "detections": detections,
        }, result.plot()


def annotate_distances(frame, detections):
    height, width = frame.shape[:2]
    for detection in detections:
        distance = detection["distance_m"]
        status = detection.get("range_status")
        if distance is None and status is None:
            continue
        x1, _, _, y2 = detection["bbox"]
        origin = (max(0, min(width - 1, int(x1))), max(0, min(height - 5, int(y2) + 18)))
        label = "Unknown distance" if distance is None else f"{distance:.1f} m"
        if status and distance is not None:
            label += f" | {status}"
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", help="Video file (defaults to webcam 0)")
    args = parser.parse_args()
    print("Starting pothole detection...")
    detector = PotholeDetector()
    cap = cv2.VideoCapture(args.video if args.video is not None else 0)
    frame_number = 0

    def post(payload):
        try:
            response = requests.post(FLASK_URL, json=payload, timeout=1)
            print("Flask response:", response.status_code, flush=True)
        except requests.RequestException as error:
            print("Could not send detection to Flask:", error, flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1
            payload, annotated = detector.detect(frame, frame_number)
            post(payload)
            print(f"Frame {frame_number}: {payload['count']} pothole(s) detected")
            for index, detection in enumerate(payload["detections"], start=1):
                print(f"    Pothole {index}: confidence = {detection['confidence']:.2f}")
            annotate_distances(annotated, payload["detections"])
            cv2.imshow("Pothole Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        post({"pothole_detected": False, "count": 0, "detections": []})


if __name__ == "__main__":
    main()
