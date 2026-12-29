# 🚦 ITMS: AI Traffic Clearing System

An AI-powered **Intelligent Traffic Management System (ITMS)** web app that lets you upload any static traffic video, automatically detect and track vehicles with **YOLOv8 Segmentation**, remove selected vehicle types seamlessly to reveal an empty road, and view a live traffic density report.

---

## ✨ Features

* **Smooth Vehicle Removal (YOLOv8-seg + Edge Feathering):** Uses `yolov8n-seg.pt` silhouette masking, median background estimation, Gaussian feathering, and temporal smoothing to remove traffic without boxy seams or flickering.
* **Selective Traffic Clearing:** Choose exactly which vehicle types to remove before processing (`Cars`, `Motorcycles`, `Buses`, `Trucks`).
* **Live Progress Bar:** Background-threaded processing with real-time frame-by-frame progress updates via `/progress/{job_id}`.
* **Traffic Analytics & Density Report:** Tracks unique vehicle IDs across the video (avoiding double-counting) and displays:
  * Total detected vs. cleared vehicles
  * Per-class breakdown (Cars, Motorcycles, Buses, Trucks)
  * Peak congestion count & timestamp
  * Overall density level (`Low`, `Moderate`, `Heavy`)
* **Side-by-Side Preview & One-Click Download:** Compare the original and cleared videos directly in the browser and download the processed MP4.

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI, Uvicorn
* **Computer Vision / AI:** OpenCV, Ultralytics YOLOv8 (`yolov8n-seg.pt`), NumPy
* **Frontend:** HTML5, CSS3, Vanilla JavaScript

---

## 📁 Project Structure

```text
ITMS-Project/
├── app.py              # FastAPI server, YOLOv8 tracking & traffic clearing pipeline
├── index.html          # Web UI with upload form, checkboxes, progress bar & dashboard
├── requirements.txt    # Python dependencies
├── uploads/            # Auto-created folder for uploaded videos
├── outputs/            # Auto-created folder for processed videos
└── README.md