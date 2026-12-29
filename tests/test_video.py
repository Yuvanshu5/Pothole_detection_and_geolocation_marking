import csv
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app
from video_processing import PotholeTracks, Simulation, VideoJob


def detection(depth=7, box=(40, 40, 60, 60), confidence=0.87):
    return {"bbox": list(box), "distance_m": depth, "confidence": confidence}


class SimulationTests(unittest.TestCase):
    def test_cardinal_movement_and_stationary(self):
        for heading, north, east in [(0, 1, 0), (90, 0, 1), (180, -1, 0), (270, 0, -1)]:
            with self.subTest(heading=heading):
                simulation = Simulation({"speed": 36, "heading": heading})
                self.assertEqual(simulation.position(0), (15, 77, heading))
                lat, lon, _ = simulation.position(5)
                self.assertAlmostEqual((lat - 15) * 111320, 50 * north, delta=0.1)
                self.assertAlmostEqual((lon - 77) * 111320 * math.cos(math.radians(15)), 50 * east, delta=0.1)
                result = simulation.locate(detection(), (15, 77, heading), 100, 100)
                self.assertAlmostEqual(result["delta_x"], 7 * east)
                self.assertAlmostEqual(result["delta_y"], 7 * north)
        self.assertEqual(Simulation({"speed": 0}).position(60), (15, 77, 0))

    def test_trajectory_interpolation_and_end(self):
        waypoints = [{"time": 0, "latitude": 15, "longitude": 179},
                     {"time": 10, "latitude": 15, "longitude": -179},
                     {"time": 20, "latitude": 16, "longitude": -179}]
        simulation = Simulation({"trajectory": json.dumps(waypoints)})
        lat, lon, heading = simulation.position(5)
        self.assertEqual((lat, lon), (15, -180))
        self.assertAlmostEqual(heading, 90, delta=1)
        self.assertEqual(simulation.position(15), (15.5, -179, 0))
        self.assertEqual(simulation.position(60), (16, -179, 0))

    def test_projection_and_range(self):
        simulation = Simulation({"range": 10, "fov": 90})
        result = simulation.locate(detection(8, (65, 40, 72.5, 60)), (15, 77, 0), 100, 100)
        self.assertAlmostEqual(result["delta_x"], 3)
        self.assertAlmostEqual(result["delta_y"], 8)
        self.assertAlmostEqual(result["pothole_latitude"], 15.00007186, places=8)
        self.assertAlmostEqual(result["pothole_longitude"], 77.00002790, places=8)
        self.assertAlmostEqual(result["distance_m"], math.hypot(8, 3))
        for depth, expected in [(10, "Within range"), (10.01, "Out of range"),
                                (None, "Unknown distance"), (-1, "Unknown distance"),
                                (float("nan"), "Unknown distance")]:
            self.assertEqual(simulation.locate(detection(depth), (15, 77, 0), 100, 100)["range_status"], expected)
        self.assertEqual(simulation.locate(detection(7), (15, 77, None), 100, 100)["range_status"],
                         "Heading unavailable")
        self.assertEqual(simulation.locate(detection(7, confidence=0.59), (15, 77, 0), 100, 100)["range_status"],
                         "Below confidence threshold")
        self.assertEqual(simulation.locate(detection(), (90, 77, 0), 100, 100)["range_status"],
                         "Projection unavailable")
        for values in [{"latitude": 91}, {"longitude": -181}, {"heading": "nan"}, {"trajectory": "{}"}]:
            with self.assertRaises(ValueError):
                Simulation(values)


class TrackingTests(unittest.TestCase):
    def test_overlapping_frames_keep_distinct_stable_ids(self):
        tracker = PotholeTracks()
        first = [{"range_status": "Within range", **detection(9, box)}
                 for box in [(10, 40, 30, 60), (31, 40, 51, 60)]]
        records = tracker.update(first, 0)
        self.assertNotEqual(records[0]["pothole_id"], records[1]["pothole_id"])
        self.assertEqual(tracker.update([{"range_status": "Unknown distance", **detection(None, (11, 40, 31, 60))}], .25), [])
        update, = tracker.update([{"range_status": "Within range", **detection(7, (12, 40, 32, 60))}], .5)
        self.assertEqual(update["pothole_id"], records[0]["pothole_id"])
        self.assertEqual(len(tracker.records), 2)


class MockDetector:
    def detect(self, frame, frame_number, *, sample_first):
        depth = 9 - 0.3 * (frame_number - 1) if (frame_number - 1) % 5 == 0 else None
        return {"detections": [detection(depth, (22, 22, 42, 42))]}, frame.copy()


class FlaskVideoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.csv = Path(self.directory.name) / "potholes.csv"
        self.csv.write_text("pothole_id,latitude,longitude,confidence,timestamp\nPold,16,77,0.8,old\n")
        self.job = VideoJob(app.save_video_potholes)
        self.addCleanup(self.job.reset)
        self.patches = [
            patch.object(app, "CSV_FILE", str(self.csv)), patch.object(app, "video_job", self.job),
            patch.object(app, "process", None), patch.object(app, "current_location", None),
            patch.object(app, "last_pothole_time", float("-inf")),
            patch.object(app, "pothole_locations", []), patch.object(app, "pending_potholes", []),
            patch.object(app, "latest_detection", {}),
            patch("video_processing.PotholeDetector", MockDetector),
        ]
        for replacement in self.patches:
            replacement.start()
            self.addCleanup(replacement.stop)
        self.client = app.app.test_client()

    def upload(self, frames, fps=25):
        path = Path(self.directory.name) / "test.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 64))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(frames):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
        finally:
            writer.release()
        return self.client.post("/video/upload", data={
            "video": (BytesIO(path.read_bytes()), "../../demo.avi"), "speed": 36, "heading": 90,
        })

    def wait_for(self, *statuses):
        for _ in range(300):
            state = self.client.get("/video/status").json
            if state["status"] in statuses:
                return state
            time.sleep(0.01)
        self.fail(f"Unexpected video state: {state['status']}")

    def test_upload_process_and_update_csv(self):
        for frames in [1, 11]:
            with self.subTest(frames=frames):
                response = self.upload(frames)
                self.assertEqual(response.status_code, 201)
                self.assertEqual(response.json["name"], "demo.avi")
                self.assertAlmostEqual(response.json["duration"], frames / 25)
                upload_path = self.job.path
                self.assertEqual(self.client.post("/video/start").status_code, 202)
                state = self.wait_for("completed", "failed")
                self.assertEqual(state["status"], "completed")
                self.assertEqual(state["processed"], frames)
                self.assertAlmostEqual(state["seconds"], (frames - 1) / 25)
                self.assertTrue(state["preview"])
                self.assertFalse(upload_path.exists())
                record, = state["potholes"]
                self.assertAlmostEqual(record["video_seconds"], state["seconds"])
                self.assertAlmostEqual(record["longitude"], state["vehicle"][1])
                self.assertGreater(record["pothole_longitude"], record["longitude"])
                self.assertEqual(self.client.post("/video/start").status_code, 409)
                self.assertEqual(self.client.post("/video/reset").json, {"status": "idle"})
        with self.csv.open(newline="") as source:
            reader = csv.DictReader(source)
            self.assertEqual(reader.fieldnames, list(app.CSV_COLUMNS))
            old, first, updated = reader
        self.assertEqual((old["pothole_id"], old["timestamp"], old["distance_m"]), ("Pold", "old", ""))
        self.assertEqual(float(first["distance_m"]), 9)
        self.assertEqual(float(updated["distance_m"]), 6)
        self.assertGreater(float(updated["longitude"]), float(first["longitude"]))

    def test_start_stop_reset_and_upload_validation(self):
        self.assertEqual(self.client.post("/video/start").status_code, 409)
        for filename in ["wrong.txt", "fake.mp4"]:
            self.assertEqual(self.client.post("/video/upload", data={
                "video": (BytesIO(b"invalid"), filename),
            }).status_code, 400)
        with patch("video_processing.MAX_VIDEO_BYTES", 2):
            result = self.client.post("/video/upload", data={"video": (BytesIO(b"abc"), "big.avi")})
            self.assertEqual(result.status_code, 400)
            self.assertIn("limit", result.json["error"])

        self.assertEqual(self.upload(100).status_code, 201)
        upload_path = self.job.path
        self.assertEqual(self.client.post("/video/start").status_code, 202)
        self.assertEqual(self.client.get("/start").status_code, 409)
        self.assertEqual(self.client.post("/video/reset").status_code, 409)
        self.client.post("/video/stop")
        self.assertEqual(self.wait_for("stopped")["status"], "stopped")
        self.assertFalse(upload_path.exists())
        self.assertEqual(self.client.post("/video/reset").status_code, 200)

    def test_three_minute_metadata_and_range_changed_after_upload(self):
        long_upload = self.upload(180, fps=1)
        self.assertEqual(long_upload.status_code, 201)
        self.assertEqual(long_upload.json["duration"], 180)
        original = self.job.path
        self.assertEqual(self.upload(1).status_code, 201)
        self.assertFalse(original.exists())

        self.assertEqual(self.client.post("/video/start", data={"range": "nan"}).status_code, 400)
        self.assertEqual(self.client.post("/video/start", data={"range": 8}).status_code, 202)
        state = self.wait_for("completed")
        self.assertEqual(state["detections"][0]["range_status"], "Out of range")
        self.assertEqual(state["potholes"], [])
        self.assertIn("Pold,16,77,0.8,old", self.csv.read_text())

    def test_webcam_endpoints(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        child = Mock()
        child.poll.return_value = None
        with patch("app.subprocess.Popen", return_value=child) as spawn:
            self.assertEqual(self.client.get("/start").status_code, 200)
            self.client.get("/start")
            spawn.assert_called_once_with([app.sys.executable, "pothole_detection.py"])
            self.assertEqual(self.client.post("/video/start").status_code, 409)
            self.assertEqual(self.client.post("/location", json={"latitude": 15, "longitude": 77}).status_code, 200)
            payload = {"pothole_detected": True, "count": 1, "detections": [detection()]}
            self.assertEqual(self.client.post("/detection", json=payload).status_code, 200)
            self.assertEqual(self.client.get("/latest-detection").json, payload)
            record, = self.client.get("/pothole-locations").json
            self.assertIsNone(record["pothole_latitude"])
            self.assertEqual(record["latitude"], 15)
            self.assertEqual(self.client.get("/stop").status_code, 200)
            child.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
