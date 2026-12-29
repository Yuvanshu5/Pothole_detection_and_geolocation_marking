import base64
from bisect import bisect_right
import json
import logging
import math
from pathlib import Path
import tempfile
from threading import Event, Lock, Thread
import time
from uuid import uuid4

import cv2

from distance_config import MAX_DETECTION_DISTANCE_METERS, MAX_DISTANCE_M
from pothole_detection import CONFIDENCE_THRESHOLD, PotholeDetector, annotate_distances
from pothole_gps import camera_displacement, destination, estimate_pothole_coordinates, gps_bearing

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_VIDEO_BYTES = 512 * 1024 * 1024
logger = logging.getLogger(__name__)


def bounded_number(value, label, minimum, maximum):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be a number") from None
    if not minimum <= number <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}")
    return number


class Simulation:
    def __init__(self, form):
        self.latitude = bounded_number(form.get("latitude", 15), "Latitude", -90, 90)
        self.longitude = bounded_number(form.get("longitude", 77), "Longitude", -180, 180)
        self.speed = bounded_number(form.get("speed", 30), "Speed", 0, 300) / 3.6
        self.heading = bounded_number(form.get("heading", 0), "Heading", 0, 360) % 360
        self.maximum_range = bounded_number(form.get("range", MAX_DETECTION_DISTANCE_METERS),
                                            "Detection range", 0.1, MAX_DISTANCE_M)
        self.fov = bounded_number(form.get("fov", 70), "Horizontal FOV", 1, 179)
        self.pitch = bounded_number(form.get("pitch", 0), "Downward pitch", -45, 45)
        self.points = []
        raw = form.get("trajectory", "").strip()
        if raw:
            try:
                points = json.loads(raw)
                if not isinstance(points, list) or not 2 <= len(points) <= 10000:
                    raise ValueError("Trajectory needs 2–10,000 timestamped points")
                for point in points:
                    seconds = bounded_number(point["time"], "Trajectory time", 0, 1e8)
                    lat = bounded_number(point["latitude"], "Trajectory latitude", -90, 90)
                    lon = bounded_number(point["longitude"], "Trajectory longitude", -180, 180)
                    if (not self.points and seconds != 0) or (self.points and seconds <= self.points[-1][0]):
                        raise ValueError("Trajectory must start at 0 with strictly increasing times")
                    self.points.append((seconds, lat, lon))
            except (TypeError, KeyError) as error:
                raise ValueError("Each trajectory point needs time, latitude and longitude") from error
        self.times = [point[0] for point in self.points]
        self.headings = []
        heading = self.heading
        for first, second in zip(self.points, self.points[1:]):
            segment_heading = gps_bearing(first[1:], second[1:])
            if segment_heading is not None:
                heading = segment_heading
            self.headings.append(heading)

    def position(self, seconds):
        if not self.points:
            lat, lon = self.latitude, self.longitude
            if seconds and self.speed:
                lat, lon = destination(lat, lon, self.speed * seconds, self.heading)
            heading = self.heading
            if self.speed and seconds:
                # The local course of a great-circle route can change over time.
                ahead = destination(self.latitude, self.longitude, self.speed * seconds + 1, self.heading)
                heading = gps_bearing((lat, lon), ahead)
                if heading is None:
                    heading = self.heading
            return lat, lon, heading
        index = min(len(self.points) - 2, bisect_right(self.times, seconds) - 1)
        start, lat, lon = self.points[index]
        end, next_lat, next_lon = self.points[index + 1]
        fraction = min(1, (seconds - start) / (end - start))
        lon_change = (next_lon - lon + 180) % 360 - 180
        return (lat + fraction * (next_lat - lat),
                (lon + fraction * lon_change + 180) % 360 - 180,
                self.headings[index])

    def locate(self, detection, position, width, height):
        depth = detection["distance_m"]
        if depth is None or not math.isfinite(depth) or not 0 < depth <= MAX_DISTANCE_M:
            return {"distance_m": None, "range_status": "Unknown distance"}
        lat, lon, heading = position
        if heading is None:
            return {"range_status": "Heading unavailable"}
        distance, east, north = camera_displacement(
            depth, detection["bbox"], width, height, heading, self.fov, self.pitch
        )
        observation = {"distance_m": distance, "range_status": "Out of range"}
        if distance > self.maximum_range:
            return observation
        if detection["confidence"] < CONFIDENCE_THRESHOLD:
            return {**observation, "range_status": "Below confidence threshold"}
        bearing = math.degrees(math.atan2(east, north))
        pothole_lat, pothole_lon = estimate_pothole_coordinates(lat, lon, math.hypot(east, north), bearing)
        if pothole_lat is None:
            return {**observation, "range_status": "Projection unavailable"}
        return {
            "range_status": "Within range", "distance_m": distance, "delta_x": east, "delta_y": north,
            "latitude": lat, "longitude": lon, "pothole_latitude": pothole_lat, "pothole_longitude": pothole_lon,
        }


def overlap(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    common = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - common
    return common / union if union > 0 else 0


class PotholeTracks:
    def __init__(self):
        self.active = {}
        self.records = {}

    def update(self, detections, seconds):
        self.active = {key: value for key, value in self.active.items() if seconds - value[1] <= 1}
        pairs = []
        for index, detection in enumerate(detections):
            for key, (box, _) in self.active.items():
                score = overlap(box, detection["bbox"])
                if score >= 0.2:
                    pairs.append((score, index, key))
        matches, used = {}, set()
        for _, index, key in sorted(pairs, reverse=True):
            if index not in matches and key not in used:
                matches[index] = key
                used.add(key)

        updated = []
        for index, detection in enumerate(detections):
            key = matches.get(index)
            if key is None:
                key = f"P{uuid4().hex}"
            self.active[key] = (detection["bbox"], seconds)
            if detection["range_status"] != "Within range":
                continue
            detection["pothole_id"] = key
            previous = self.records.get(key)
            if previous is None or detection["distance_m"] <= previous["distance_m"] - 0.25:
                record = {**detection, "video_seconds": seconds}
                self.records[key] = record
                updated.append(record)
        return updated


def inspect_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (math.isfinite(fps) and fps > 0 and math.isfinite(total) and total >= 1):
            raise ValueError("Video must provide a valid frame rate and frame count")
        success, frame = capture.read()
        if not success:
            raise ValueError("OpenCV could not decode this video")
        height, width = frame.shape[:2]
        return {"fps": fps, "frames": int(total), "duration": total / fps, "width": width, "height": height}
    finally:
        capture.release()


class VideoJob:
    def __init__(self, persist):
        self.persist = persist
        self.lock = Lock()
        self.cancel = Event()
        self.directory = None
        self.state = {"status": "idle"}

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def upload(self, upload, simulation):
        name = Path(upload.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise ValueError("Choose an MP4, AVI, MOV or MKV video")
        with self.lock:
            if self.state["status"] in {"running", "stopping"}:
                raise RuntimeError("Stop the current video before uploading another")
            directory = tempfile.TemporaryDirectory(prefix="pothole-video-")
            path = Path(directory.name) / ("video" + suffix)
            try:
                with path.open("wb") as target:
                    size = 0
                    while chunk := upload.stream.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_VIDEO_BYTES:
                            raise ValueError("Video exceeds the 512 MiB limit")
                        target.write(chunk)
                metadata = inspect_video(path)
            except BaseException:
                directory.cleanup()
                raise
            self.cleanup()
            self.directory = directory
            self.path = path
            self.simulation = simulation
            self.state = {"status": "ready", "job_id": uuid4().hex, "name": name, **metadata,
                          "processed": 0}

    def cleanup(self):
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None

    def start(self, simulation=None):
        with self.lock:
            if self.state["status"] != "ready":
                raise RuntimeError("Upload a video before starting")
            if simulation is not None:
                self.simulation = simulation
            self.cancel.clear()
            self.state["status"] = "running"
            Thread(target=self.run, daemon=True).start()

    def stop(self):
        with self.lock:
            if self.state["status"] == "running":
                self.cancel.set()
                self.state["status"] = "stopping"

    def reset(self):
        with self.lock:
            if self.state["status"] in {"running", "stopping"}:
                raise RuntimeError("Wait for the video to stop before resetting")
            self.cleanup()
            self.state = {"status": "idle"}

    def run(self):
        capture = None
        tracks = PotholeTracks()
        status, error = "completed", None
        try:
            detector = PotholeDetector()
            capture = cv2.VideoCapture(str(self.path))
            job = self.snapshot()
            fps = job["fps"]
            start = time.monotonic()
            frame_number = 0
            while not self.cancel.is_set():
                ok, frame = capture.read()
                if not ok:
                    if frame_number == 0:
                        raise ValueError("The uploaded video could not be read")
                    break
                seconds = frame_number / fps
                if self.cancel.wait(max(0, start + seconds - time.monotonic())):
                    break
                frame_number += 1
                payload, annotated = detector.detect(frame, frame_number, sample_first=True)
                if self.cancel.is_set():
                    break
                position = self.simulation.position(seconds)
                height, width = frame.shape[:2]
                detections = payload["detections"]
                for detection in detections:
                    detection.update(self.simulation.locate(detection, position, width, height))
                changed = tracks.update(detections, seconds)
                if changed:
                    self.persist(changed)
                annotate_distances(annotated, detections)
                scale = min(1, 720 / max(width, height))
                preview = cv2.resize(annotated, (max(1, round(width * scale)), max(1, round(height * scale))))
                encoded, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                with self.lock:
                    if detections and payload.get("depth_sampled", False):
                        self.state["depth_sample"] = {"seconds": seconds, "detections": detections}
                    self.state.update(processed=frame_number, seconds=seconds, vehicle=position,
                                      detections=detections, potholes=list(tracks.records.values()),
                                      preview=base64.b64encode(jpeg).decode("ascii") if encoded else None)
            if not self.cancel.is_set() and frame_number < job["frames"]:
                raise ValueError("Decoding ended before the reported frame count")
        except Exception:
            logger.exception("Video processing failed")
            status, error = "failed", "Video processing failed. Check the server log for details."
        finally:
            if capture is not None:
                capture.release()
            with self.lock:
                try:
                    self.cleanup()
                finally:
                    self.state.update(status="stopped" if self.cancel.is_set() and status != "failed" else status,
                                      error=error)
