from flask import Flask, render_template, request, jsonify
import subprocess
import sys
import csv
import os
import math
import tempfile
import time
from datetime import datetime
from threading import Lock
from uuid import uuid4

from video_processing import MAX_VIDEO_BYTES, Simulation, VideoJob

from pothole_gps import estimate_pothole_coordinates, gps_bearing

app = Flask(__name__)
CSV_FILE = "potholes.csv"
current_location = None
pothole_locations = []
last_pothole_time = float("-inf")
pending_potholes = []
state_lock = Lock()
control_lock = Lock()
CSV_COLUMNS = (
    "pothole_id", "latitude", "longitude", "confidence", "timestamp",
    "distance_m", "pothole_latitude", "pothole_longitude",
)

process = None

latest_detection = {
    "pothole_detected": False,
    "count": 0,
    "detections": []
}

def initialize_csv():
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, newline="") as file:
            reader = csv.reader(file)
            header = next(reader, [])
            if header == list(CSV_COLUMNS):
                return
            if header and header != list(CSV_COLUMNS[:5]):
                raise ValueError(f"Unexpected CSV header in {CSV_FILE}")
            rows = [row + [""] * (len(CSV_COLUMNS) - len(row)) if row else row
                    for row in reader]
    else:
        rows = []

    # Replace atomically so readers never see a partially migrated file.
    with tempfile.NamedTemporaryFile(mode="w", newline="", delete=False,
                                     dir=os.path.dirname(CSV_FILE) or ".") as file:
        temp_path = file.name
    try:
        with open(temp_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(rows)
        os.replace(temp_path, CSV_FILE)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def save_potholes_to_csv(potholes):
    initialize_csv()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(CSV_FILE, mode="a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        for pothole in potholes:
            writer.writerow({
                **pothole,
                "pothole_id": f"P{uuid4().hex}",
                "timestamp": timestamp,
            })


def save_video_potholes(observations):
    """Upsert video tracks while preserving webcam and historical records."""
    with state_lock:
        initialize_csv()
        with open(CSV_FILE, newline="") as source:
            rows = list(csv.DictReader(source))
        indices = {row["pothole_id"]: index for index, row in enumerate(rows)}
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for observation in observations:
            key = observation["pothole_id"]
            row = {column: observation.get(column) for column in CSV_COLUMNS}
            row["timestamp"] = timestamp
            if key in indices:
                rows[indices[key]] = row
            else:
                indices[key] = len(rows)
                rows.append(row)

        with tempfile.NamedTemporaryFile(mode="w", newline="", delete=False,
                                         dir=os.path.dirname(CSV_FILE) or ".") as target:
            path = target.name
            try:
                writer = csv.DictWriter(target, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
                target.flush()
                os.fsync(target.fileno())
                target.close()
                os.replace(path, CSV_FILE)
            finally:
                if os.path.exists(path):
                    os.unlink(path)


video_job = VideoJob(save_video_potholes)


@app.post("/video/upload")
def upload_video():
    # Bound the multipart request as well as the video field itself.
    request.max_content_length = MAX_VIDEO_BYTES + 1024 * 1024
    upload = request.files.get("video")
    if upload is None:
        return jsonify(error="Select a video to upload"), 400
    try:
        video_job.upload(upload, Simulation(request.form))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except RuntimeError as error:
        return jsonify(error=str(error)), 409
    return jsonify(video_job.snapshot()), 201


@app.get("/video/status")
def video_status():
    response = jsonify(video_job.snapshot())
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/video/start")
def start_video():
    with control_lock:
        if process is not None and process.poll() is None:
            return jsonify(error="Stop the webcam before starting video processing"), 409
        try:
            video_job.start(Simulation(request.form) if request.form else None)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except RuntimeError as error:
            return jsonify(error=str(error)), 409
    return jsonify(video_job.snapshot()), 202


@app.post("/video/stop")
def stop_video():
    video_job.stop()
    return jsonify(video_job.snapshot())


@app.post("/video/reset")
def reset_video():
    try:
        video_job.reset()
    except RuntimeError as error:
        return jsonify(error=str(error)), 409
    return jsonify(video_job.snapshot())


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/location", methods=["POST"])
def receive_location():
    global current_location

    location = request.get_json()
    try:
        point = (float(location["latitude"]), float(location["longitude"]))
        if not (-90 <= point[0] <= 90 and -180 <= point[1] <= 180):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid latitude and longitude are required"}), 400

    heading = location.get("heading")
    with state_lock:
        if not (isinstance(heading, (int, float)) and math.isfinite(heading)
                and 0 <= heading < 360):
            heading = None
            if current_location is not None:
                previous = (current_location["latitude"], current_location["longitude"])
                heading = gps_bearing(previous, point)
        current_location = {"latitude": point[0], "longitude": point[1], "heading": heading}

    status = "available" if heading is not None else "missing"
    return jsonify({"status": "location received", "heading_status": status})


def potholes_at_location(detections, location):
    potholes = []
    for detection in detections:
        distance_m = detection.get("distance_m")
        latitude, longitude = estimate_pothole_coordinates(
            location["latitude"], location["longitude"], distance_m, location["heading"]
        )
        potholes.append({
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "confidence": detection["confidence"],
            "distance_m": distance_m,
            "pothole_latitude": latitude,
            "pothole_longitude": longitude,
        })
    return potholes


@app.route("/detection", methods=["POST"])
def receive_detection():
    global latest_detection, last_pothole_time, pending_potholes

    payload = request.get_json()
    with state_lock:
        latest_detection = payload
        now = time.monotonic()
        if now - last_pothole_time >= 10:
            detections = payload.get("detections", []) if payload.get("pothole_detected") else []
            potholes = potholes_at_location(detections, current_location) if current_location else []
            if potholes and not payload.get("depth_sampled", True):
                # Give the next sampled frame a chance to supply distances.
                pending_potholes = pending_potholes or potholes
            else:
                batch = potholes
                if pending_potholes and not any(p["distance_m"] is not None for p in potholes):
                    batch = pending_potholes
                if batch:
                    save_potholes_to_csv(batch)
                    pothole_locations.extend(batch)
                    last_pothole_time = now
                pending_potholes = []

    return jsonify({"status": "received"})


@app.route("/latest-detection")
def get_latest_detection():
    return jsonify(latest_detection)

@app.route("/pothole-locations")
def get_pothole_locations():
    return jsonify(pothole_locations)


@app.route("/start")
def start_detection():
    global process

    with control_lock:
        if video_job.snapshot()["status"] in {"running", "stopping"}:
            return "Stop video processing before starting the webcam.", 409
        if process is not None and process.poll() is None:
            return "Pothole detection is already running!"

        process = subprocess.Popen([sys.executable, "pothole_detection.py"])

    return "Pothole detection started! Check the OpenCV window."


@app.route("/stop")
def stop_detection():
    global process, pending_potholes, last_pothole_time

    with control_lock:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
            process = None
            with state_lock:
                if pending_potholes:
                    save_potholes_to_csv(pending_potholes)
                    pothole_locations.extend(pending_potholes)
                    pending_potholes = []
                    last_pothole_time = time.monotonic()
            return "Pothole detection stopped!"

        return "Pothole detection is not running."


if __name__ == "__main__":
    initialize_csv()
    app.run(debug=False)
