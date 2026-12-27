<div align="center">

# 🚗 Vehicle Detection & Counting with YOLOv5 + DeepSORT

**Real-time Traffic Vehicle Detection, Multi-Object Tracking, and Counting Web App with Django**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT_%28osnet__x0__25%29-4B5563?style=for-the-badge)](https://github.com/phamvanminh7531/car_counting_yolov5_deepsort)
[![OpenCV](https://img.shields.io/badge/OpenCV-Video_Stream-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Django](https://img.shields.io/badge/Django-MJPEG_Streaming-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![YouTube](https://img.shields.io/badge/Demo-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=KchN_OKEN-c)

<p>
  <strong>🌐 Language / Ngôn ngữ:</strong>
  <a href="./README.md">Tiếng Việt</a> | <strong>English</strong>
</p>

</div>

---

## 🎬 Video Demo & Sample Output

<div align="center">
  <img src="demo.jpg" alt="YOLOv5 + DeepSORT vehicle detection and counting output" width="85%" />
  <p><em>Bounding boxes, persistent track IDs, confidence scores, and live line-crossing counter</em></p>
</div>

[![Car Detection and Counting realtime with Yolov5 + Deepsort](https://img.youtube.com/vi/KchN_OKEN-c/hqdefault.jpg)](https://www.youtube.com/watch?v=KchN_OKEN-c)

**[▶ Watch "Car Detection and Counting realtime with Yolov5 + Deepsort" (10:26) on YouTube](https://www.youtube.com/watch?v=KchN_OKEN-c)**

---

## 📖 Overview

This **Django** web application lets users upload a traffic video and receive a **real-time MJPEG stream** displaying detected vehicles, persistent tracking IDs, and a live vehicle count:

1. **Object Detection (`YOLOv5`):** Detects vehicles (`class: car`) per frame using custom weights `car_detect_core/best.pt` (`640×640`).
2. **Multi-Object Tracking (`DeepSORT`):** Assigns unique persistent IDs across frames using the `osnet_x0_25` ReID feature extractor to prevent double-counting.
3. **Line-Crossing Counter (`count_obj`):** Checks each bounding box centroid; when it crosses the green horizontal line (`y > h - 150`) with an unseen track ID, the counter increments by 1.
4. **Live Web Streaming (`StreamingHttpResponse`):** Streams annotated JPEG frames (`multipart/x-mixed-replace; boundary=frame`) directly to the browser via `/video_feed/`.

---

## ⚙️ Model & Tracking Configuration

### YOLOv5 (`car_detect_core/car_data.yaml`, `home/views.py`)
| Parameter | Value |
| --- | --- |
| Weights | `car_detect_core/best.pt` |
| Classes (`nc: 1`) | `['car']` |
| Input size | `640 × 640` |
| `conf_thres` | `0.25` |
| `iou_thres` | `0.45` |
| `max_det` | `1000` |
| Counting line (`line_value`) | `h - 150` px (green horizontal line) |

### DeepSORT (`car_detect_core/deep_sort.yaml`)
| Parameter | Value | Description |
| --- | --- | --- |
| `MODEL_TYPE` | `osnet_x0_25` | ReID backbone for appearance embeddings |
| `MAX_DIST` | `0.1` | Maximum cosine distance for valid matches |
| `MAX_IOU_DISTANCE` | `0.7` | IoU gating threshold for association |
| `MAX_AGE` | `30` | Max missed frames before deleting a track |
| `N_INIT` | `3` | Consecutive hits required to confirm a track |
| `NN_BUDGET` | `100` | Maximum appearance gallery size |

---

## 🔌 Routes

| Method | Endpoint | Description |
| :-: | --- | --- |
| `GET` | `/` | Video upload UI |
| `POST` | `/video_feed/` | Accepts uploaded video (`form-data` field `video`), stores under `videos/`, and streams annotated MJPEG frames with live counts |

---

## 📁 Project Structure

```text
car_counting_yolov5_deepsort/
├── car_detect_core/
│   ├── best.pt                  # Custom-trained YOLOv5 weights ('car' class)
│   ├── car_data.yaml            # YOLOv5 dataset/class config
│   ├── deep_sort.yaml           # DeepSORT hyperparameters
│   ├── detect.py                # Standalone detection script
│   ├── deep_sort/               # DeepSORT tracker & ReID (osnet)
│   ├── models/ & utils/         # YOLOv5 core modules
├── car_detecting_system/        # Django settings & URL routing
├── home/
│   ├── views.py                 # YOLOv5 + DeepSORT + counting + MJPEG streaming
│   └── urls.py
├── static/                      # Frontend static assets
├── videos/                      # Uploaded video storage
├── demo.jpg                     # Sample output image
├── requirements.txt
└── manage.py
```

---

## 🚀 Local Setup

```bash
git clone https://github.com/phamvanminh7531/car_counting_yolov5_deepsort.git
cd car_counting_yolov5_deepsort

python -m venv env
# Windows: env\Scripts\activate
# macOS / Linux: source env/bin/activate

pip install -r requirements.txt
# Install web/video packages if not already present:
pip install django opencv-python

python manage.py runserver
```

Open `http://127.0.0.1:8000/` and upload a traffic video to start live detection and counting.

> **CPU-only note:** In `home/views.py`, change `use_cuda=True` to `use_cuda=False` when initializing `DeepSort(...)` if no CUDA GPU is available.

---

## 🔭 Future Improvements
- Move global `count` and `data` variables into per-stream state to safely handle concurrent uploads.
- Support configurable counting lines, multi-class vehicle detection (motorbikes, buses, trucks), and CSV traffic reports.

---

<div align="center">
  Made with ❤️ by <strong>Pham Van Minh</strong>
</div>
