import os
import shutil
import threading
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

app = FastAPI()

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLOv8 segmentation model
model = YOLO("yolov8n-seg.pt")
ALL_VEHICLE_CLASSES = [2, 3, 5, 7]  # 2: car, 3: motorcycle, 5: bus, 7: truck
CLASS_NAMES = {2: "cars", 3: "motorcycles", 5: "buses", 7: "trucks"}

# Store live progress and analytics for each processing job
jobs = {}


def remove_traffic_from_video(
    job_id: str,
    input_path: str,
    output_path: str,
    original_url: str,
    output_url: str,
    classes_to_remove: list[int],
):
    try:
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        # Stage 1: Build clean empty road background (0% -> 15%)
        jobs[job_id]["status"] = "Building clean empty road background..."
        sample_count = min(60, max(10, total_frames))
        frame_indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)
        sample_frames = []

        for i, idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                sample_frames.append(frame)
            jobs[job_id]["progress"] = int(((i + 1) / len(frame_indices)) * 15)

        empty_road = np.median(sample_frames, axis=0).astype(np.float32)

        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        dilate_kernel = np.ones((9, 9), np.uint8)
        prev_alpha = None

        # Analytics tracking sets (counts ALL vehicles, even if not removed)
        seen_ids = {
            "cars": set(),
            "motorcycles": set(),
            "buses": set(),
            "trucks": set(),
        }
        removed_ids = set()
        peak_count = 0
        peak_frame = 0

        # Stage 2: Track, count & selectively remove vehicles (15% -> 100%)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            results = model.track(
                frame,
                classes=ALL_VEHICLE_CLASSES,
                conf=0.25,
                persist=True,
                verbose=False,
            )
            mask = np.zeros((height, width), dtype=np.uint8)
            frame_vehicle_count = 0

            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    frame_vehicle_count += len(r.boxes)
                    cls_list = r.boxes.cls.cpu().numpy().astype(int)
                    ids = (
                        r.boxes.id.cpu().numpy().astype(int)
                        if r.boxes.id is not None
                        else [f"f{frame_idx}_{i}" for i in range(len(cls_list))]
                    )

                    for i, (track_id, cls_id) in enumerate(zip(ids, cls_list)):
                        label = CLASS_NAMES.get(cls_id)
                        clean_id = int(track_id) if isinstance(track_id, (int, np.integer)) else track_id
                        if label:
                            seen_ids[label].add(clean_id)

                        # Only mask/remove if this vehicle's class was selected by the user
                        if cls_id in classes_to_remove:
                            removed_ids.add(clean_id)
                            if r.masks is not None and i < len(r.masks.data):
                                m = r.masks.data[i].cpu().numpy()
                                m_resized = cv2.resize(m, (width, height))
                                mask[m_resized > 0.4] = 255

            if frame_vehicle_count > peak_count:
                peak_count = frame_vehicle_count
                peak_frame = frame_idx

            mask = cv2.dilate(mask, dilate_kernel, iterations=2)
            current_alpha = cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32) / 255.0

            if prev_alpha is None:
                smooth_alpha = current_alpha
            else:
                smooth_alpha = np.maximum(current_alpha, prev_alpha * 0.75)

            prev_alpha = smooth_alpha
            alpha_3ch = np.dstack([smooth_alpha, smooth_alpha, smooth_alpha])

            frame_float = frame.astype(np.float32)
            blended = (empty_road * alpha_3ch) + (frame_float * (1.0 - alpha_3ch))
            out.write(blended.astype(np.uint8))

            pct = 15 + int((frame_idx / total_frames) * 85)
            jobs[job_id]["progress"] = min(pct, 99)
            jobs[job_id]["status"] = f"Processing frame {frame_idx} / {total_frames}..."

        cap.release()
        out.release()

        counts = {k: len(v) for k, v in seen_ids.items()}
        total_unique = sum(counts.values())
        peak_time_sec = round(peak_frame / fps, 1)

        if peak_count >= 12:
            density = "Heavy"
        elif peak_count >= 5:
            density = "Moderate"
        else:
            density = "Low"

        removed_labels = [CLASS_NAMES[c].capitalize() for c in classes_to_remove if c in CLASS_NAMES]

        jobs[job_id].update({
            "progress": 100,
            "status": f"Done! Removed: {', '.join(removed_labels) if removed_labels else 'None'}.",
            "done": True,
            "original_url": original_url,
            "cleared_url": output_url,
            "stats": {
                "total": total_unique,
                "removed": len(removed_ids),
                "cars": counts["cars"],
                "motorcycles": counts["motorcycles"],
                "buses": counts["buses"],
                "trucks": counts["trucks"],
                "peak_count": peak_count,
                "peak_time": f"{peak_time_sec}s",
                "density": density,
            },
        })
    except Exception as e:
        jobs[job_id].update({
            "progress": 0,
            "status": f"Error: {str(e)}",
            "error": True,
            "done": True,
        })


@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/clear-traffic")
async def clear_traffic(
    file: UploadFile = File(...),
    remove_classes: str = Form("2,3,5,7"),
):
    job_id = str(uuid.uuid4())[:8]
    safe_name = f"{job_id}_{file.filename}"
    input_path = os.path.join(UPLOAD_DIR, safe_name)
    output_filename = f"cleared_{safe_name}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # Parse selected class IDs from the frontend checkboxes
    classes_to_remove = [
        int(c.strip())
        for c in remove_classes.split(",")
        if c.strip().isdigit() and int(c.strip()) in ALL_VEHICLE_CLASSES
    ]

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    original_url = f"/uploads/{safe_name}"
    output_url = f"/outputs/{output_filename}"

    jobs[job_id] = {
        "progress": 0,
        "status": "Starting AI pipeline...",
        "done": False,
        "error": False,
        "original_url": original_url,
        "cleared_url": output_url,
        "stats": None,
    }

    thread = threading.Thread(
        target=remove_traffic_from_video,
        args=(job_id, input_path, output_path, original_url, output_url, classes_to_remove),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/progress/{job_id}")
def get_progress(job_id: str):
    if job_id not in jobs:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return jobs[job_id]


app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")