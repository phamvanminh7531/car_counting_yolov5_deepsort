<div align="center">

# 🚗 Vehicle Detection & Counting with YOLOv5 + DeepSORT

**Hệ thống nhận dạng, theo dõi và đếm phương tiện giao thông theo thời gian thực trên nền tảng Django**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv5-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT_%28osnet__x0__25%29-4B5563?style=for-the-badge)](https://github.com/phamvanminh7531/car_counting_yolov5_deepsort)
[![OpenCV](https://img.shields.io/badge/OpenCV-Video_Stream-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Django](https://img.shields.io/badge/Django-MJPEG_Streaming-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![YouTube](https://img.shields.io/badge/Demo-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=KchN_OKEN-c)

<p>
  <strong>🌐 Ngôn ngữ / Language:</strong>
  <strong>Tiếng Việt</strong> | <a href="./README.en.md">English</a>
</p>

</div>

---

## 🎬 Video Demo & Ảnh kết quả

<div align="center">
  <img src="demo.jpg" alt="Kết quả nhận dạng và đếm xe bằng YOLOv5 + DeepSORT" width="85%" />
  <p><em>Bounding box, Track ID, điểm tin cậy (confidence) và bộ đếm trực tiếp khi phương tiện đi qua vạch xanh</em></p>
</div>

[![Car Detection and Counting realtime with Yolov5 + Deepsort](https://img.youtube.com/vi/KchN_OKEN-c/hqdefault.jpg)](https://www.youtube.com/watch?v=KchN_OKEN-c)

**[▶ Xem video demo "Car Detection and Counting realtime with Yolov5 + Deepsort" (10:26) trên YouTube](https://www.youtube.com/watch?v=KchN_OKEN-c)**

---

## 📖 Giới thiệu

Ứng dụng web **Django** cho phép tải video giao thông lên và **stream trực tiếp (MJPEG)** kết quả nhận dạng, theo dõi đa đối tượng (Multi-Object Tracking) và đếm số lượng xe ô tô theo thời gian thực:

1. **Object Detection (`YOLOv5`):** Phát hiện phương tiện (`class: car`) trên từng khung hình bằng trọng số tùy biến `car_detect_core/best.pt` (`640×640`).
2. **Object Tracking (`DeepSORT`):** Gán ID duy nhất cho từng phương tiện qua các khung hình liên tiếp bằng mô hình trích xuất đặc trưng `osnet_x0_25` để tránh đếm trùng.
3. **Line-Crossing Counting (`count_obj`):** Kiểm tra tâm bounding box; khi xe đi qua vạch ngang màu xanh (`y > h - 150`) và `ID` chưa từng được ghi nhận, bộ đếm tự động tăng thêm 1.
4. **Web Streaming (`StreamingHttpResponse`):** Trả luồng frame JPEG (`multipart/x-mixed-replace; boundary=frame`) trực tiếp lên trình duyệt qua endpoint `/video_feed/`.

---

## ⚙️ Cấu hình mô hình & Tracking

### YOLOv5 (`car_detect_core/car_data.yaml`, `home/views.py`)
| Tham số | Giá trị |
| --- | --- |
| Trọng số | `car_detect_core/best.pt` |
| Lớp đối tượng (`nc: 1`) | `['car']` |
| Kích thước ảnh đầu vào | `640 × 640` |
| `conf_thres` | `0.25` |
| `iou_thres` | `0.45` |
| `max_det` | `1000` |
| Vị trí vạch đếm (`line_value`) | `h - 150` px (màu xanh lá) |

### DeepSORT (`car_detect_core/deep_sort.yaml`)
| Tham số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `MODEL_TYPE` | `osnet_x0_25` | Mô hình ReID trích xuất đặc trưng ngoại hình |
| `MAX_DIST` | `0.1` | Ngưỡng khoảng cách đặc trưng tối đa |
| `MAX_IOU_DISTANCE` | `0.7` | Ngưỡng khoảng cách IoU để ghép cặp |
| `MAX_AGE` | `30` | Số frame tối đa giữ track khi bị che khuất |
| `N_INIT` | `3` | Số frame liên tiếp để xác nhận track mới |
| `NN_BUDGET` | `100` | Kích thước bộ nhớ lưu đặc trưng ngoại hình |

---

## 🔌 Routes chính

| Phương thức | Endpoint | Mô tả |
| :-: | --- | --- |
| `GET` | `/` | Giao diện upload video giao thông (`templates/home/index.html` / `home`) |
| `POST` | `/video_feed/` | Nhận file video (`form-data` key: `video`), lưu vào `videos/` và trả luồng MJPEG đã đánh dấu box, ID & số đếm |

---

## 📁 Cấu trúc thư mục

```text
car_counting_yolov5_deepsort/
├── car_detect_core/
│   ├── best.pt                  # Trọng số YOLOv5 đã huấn luyện cho class 'car'
│   ├── car_data.yaml            # Cấu hình dữ liệu/nhãn YOLOv5
│   ├── deep_sort.yaml           # Cấu hình DeepSORT
│   ├── detect.py                # Script nhận dạng độc lập
│   ├── deep_sort/               # Module DeepSORT & ReID (osnet)
│   ├── models/ & utils/         # Mã nguồn lõi YOLOv5
├── car_detecting_system/        # Cấu hình Django (settings, urls, wsgi/asgi)
├── home/
│   ├── views.py                 # Pipeline YOLOv5 + DeepSORT + đếm xe + MJPEG stream
│   └── urls.py
├── static/                      # Assets giao diện
├── videos/                      # Thư mục lưu video upload
├── demo.jpg                     # Ảnh kết quả minh họa
├── requirements.txt
└── manage.py
```

---

## 🚀 Hướng dẫn cài đặt & chạy Local

```bash
git clone https://github.com/phamvanminh7531/car_counting_yolov5_deepsort.git
cd car_counting_yolov5_deepsort

python -m venv env
# Windows: env\Scripts\activate
# macOS / Linux: source env/bin/activate

pip install -r requirements.txt
# Cài thêm gói web/ảnh nếu môi trường chưa có:
pip install django opencv-python

python manage.py runserver
```

Truy cập `http://127.0.0.1:8000/`, tải lên một file video giao thông để bắt đầu nhận dạng và đếm xe.

> **Lưu ý khi chạy trên máy không có GPU (CPU-only):** Trong `home/views.py`, đổi tham số `use_cuda=True` khi khởi tạo `DeepSort(...)` thành `use_cuda=False`.

---

## 🔭 Hướng cải thiện
- Chuyển biến toàn cục `count`, `data` sang phạm vi từng phiên request (local state) để hỗ trợ nhiều người dùng upload video đồng thời.
- Cho phép người dùng cấu hình tọa độ vạch đếm, chọn nhiều loại phương tiện (xe máy, ô tô, xe buýt, xe tải) và xuất báo cáo thống kê CSV.

---

<div align="center">
  Made with ❤️ by <strong>Phạm Văn Minh</strong>
</div>
