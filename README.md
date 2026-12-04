# Smart Traffic Enforcement System (Hệ thống Giám sát & Phạt Nguội Giao thông Thông minh)

> **HUST ITS — Edge AI trên Rockchip RK3588 NPU**  
> Hệ thống giám sát giao thông thời gian thực tích hợp phát hiện & theo dõi phương tiện, đếm lưu lượng, phát hiện vượt đèn đỏ, không đội mũ bảo hiểm, phát hiện cháy, nắn phẳng & nhận dạng biển số xe (ALPR) và phát trực tuyến qua Flask MJPEG.

---

## 1. Tổng quan dự án (Project Overview)

Hệ thống được thiết kế để chạy trực tiếp trên thiết bị biên **RK3588** sử dụng `rknnlite` (`RKNNLite`), tận dụng đồng thời **3 nhân NPU (`NPU_CORE_0`, `NPU_CORE_1`, `NPU_CORE_2`)** theo kiến trúc đa luồng bất đồng bộ nhằm đảm bảo độ trễ thấp cho luồng hiển thị chính trong khi vẫn xử lý các tác vụ nặng (phân tích vi phạm, nắn phẳng biển số, OCR) ở nền.

### Các tính năng chính
- **Phát hiện & Theo dõi phương tiện (Vehicle Detection & Tracking):** Nhận diện 5 loại phương tiện (`motorbike`, `car`, `bus`, `truck`, `bicycle`) bằng YOLOv8 kết hợp `supervision.ByteTrack` và bỏ phiếu nhãn lịch sử (`class_votes`) chống nhấp nháy nhãn.
- **Đếm lưu lượng giao thông (Traffic Counting):** Đếm phương tiện độc lập dựa trên ngưỡng diện tích bounding box khi xe tiến vào vùng quan sát.
- **Giám sát đèn giao thông & Vượt đèn đỏ (Red Light Violation):** Nhận diện trạng thái đèn (`red`, `yellow`, `green`) và kiểm tra quỹ đạo xe cắt qua hệ thống 2 vạch xiên nội suy (`LINE_BLUE` → `LINE_RED`).
- **Phát hiện không đội mũ bảo hiểm (Helmet Detection):** Kiểm tra xe máy vi phạm không đội mũ bảo hiểm trên ảnh crop độ phân giải `224x224`.
- **Nắn phẳng & Đọc biển số tự động (Pose-based Plate Rectification + PaddleOCR):** Dùng YOLOv8-Pose tìm 4 góc biển số, biến đổi phối cảnh (`cv2.warpPerspective`), tự động tách biển 1 dòng / 2 dòng theo tỷ lệ khung hình (`aspect_ratio > 2.4`) và giải mã CTC với PaddleOCR.
- **Cảnh báo hỏa hoạn (Fire Detection):** Chạy song song mô hình phát hiện cháy trên luồng giám sát tĩnh và hiển thị cảnh báo trực tiếp lên giao diện.
- **Web Dashboard & Stream:** Cung cấp giao diện web Flask (`/`, `/video_feed`) truyền phát MJPEG `1280x720` kèm bảng thống kê lưu lượng và số lượng vi phạm.

---

## 2. Kiến trúc hệ thống & Phân bổ NPU (System Architecture)

```mermaid
flowchart LR
    IN["Video MP4 / RTSP Stream"] --> BUF["frame_buffer (deque maxlen=1)"]

    BUF --> CORE0["Main Thread (NPU_CORE_0)<br/>vehicle.rknn + ByteTrack"]
    CORE0 --> VOTE["Class Voting & Area Counting"]
    VOTE --> TRIP["Dual-Line Tripwire / Moto Trigger"]
    TRIP -->|saved_crop| Q2["core2_queue (maxsize=100)"]
    CORE0 -->|every 10 frames| Q1["core1_queue (maxsize=2)"]

    Q1 --> CORE1["Worker 1 (NPU_CORE_1)<br/>traffic_light.rknn + fire.rknn"]
    CORE1 --> STATE["GLOBAL_STATE (Light / Fire)"]
    STATE --> CORE0

    Q2 --> CORE2["Worker 2 (NPU_CORE_2 & CORE_0)<br/>helmet.rknn -> plate_fp.rknn -> paddle_ocr.rknn"]
    CORE2 --> OUT1["flat_plates_debug/ & violation_crops/"]
    CORE2 -->|update label & count| CORE0

    CORE0 --> FLASK["Flask MJPEG Server (:5000/video_feed)"]
```

### Phân bổ tài nguyên trên 3 nhân NPU RK3588

| Luồng xử lý | Nhân NPU | Mô hình sử dụng | Tần suất / Kích hoạt |
| :--- | :--- | :--- | :--- |
| `main_inference_loop` | `NPU_CORE_0` | `vehicle.rknn` (`640x640`) | Mọi khung hình từ `frame_buffer` |
| `worker_core1_static_monitor` | `NPU_CORE_1` | `traffic_light.rknn` (`640x640`), `fire.rknn` (`640x640`) | Mỗi 10 khung hình (`global_frame_count % 10 == 0`) |
| `worker_core2_violation_handler` | `NPU_CORE_2` & `NPU_CORE_0` | `helmet.rknn` (`224x224`, Core 2), `plate_fp.rknn` (`640x640`, Core 2), `paddle_ocr.rknn` (`48x320`, Core 0) | Bất đồng bộ qua `core2_queue` khi có xe cần kiểm tra/vi phạm |

---

## 3. Chi tiết các thuật toán & Tối ưu hóa

### 3.1. Hậu xử lý RKNN tốc độ cao ([`yolov8_utils.py`](yolov8_utils.py))
- **Caching ma trận Grid & DFL (`_GRID_CACHE`, `_DFL_CACHE`):** Khởi tạo lưới tọa độ và trọng số Distribution Focal Loss một lần duy nhất theo kích thước feature map, giảm tải cấp phát bộ nhớ trên CPU cho từng frame.
- **OpenCV C++ NMS (`nms_boxes_cv2`):** Thay thế vòng lặp NMS Python thuần bằng `cv2.dnn.NMSBoxes` giúp tăng tốc đáng kể khi mật độ phương tiện đông.
- **YOLOv8-Pose Decoding (`post_process_pose`):** Giải mã tensor `[1, 17, 8400]` trả về bounding box, confidence và 4 cặp tọa độ keypoints góc biển số.
- **CTC Greedy Decode (`ocr_decode`):** Loại bỏ token blank (index `0`) và các ký tự lặp liên tiếp theo bộ từ điển 33 ký tự (`0-9`, `A-Z` không gồm `I, J, O, Q, R, W`, cùng `-`, `.`).

### 3.2. Logic phát hiện vi phạm & Ghi nợ khung hình
- **Chống nhấp nháy nhãn (`class_votes`):** Mỗi `track_id` tích lũy số phiếu dự đoán qua từng frame và lấy nhãn chiếm đa số; đồng thời trong hậu xử lý thô, `bicycle` có confidence `< 0.65` được chuyển thành `motorbike` để giảm nhầm lẫn xe máy/xe đạp.
- **Lưới ranh giới 2 vạch xiên (`get_y_on_line`):** Nội suy tuyến tính tọa độ `y` trên hai đoạn thẳng xiên `LINE_BLUE` (vạch vào vùng ngắm) và `LINE_RED` (vạch dừng ngã tư). Xe được xác định vượt đèn đỏ khi thỏa điều kiện đi từ dưới vạch xanh/vạch đỏ cắt qua vạch đỏ lúc `GLOBAL_STATE["traffic_light"] == "red"`.
- **Cơ chế "Ghi nợ khung hình" (`needs_push` + `saved_crop`):** Khi xe kích hoạt sự kiện vi phạm, vùng ảnh crop gốc (`clean_frame` mở rộng biên `[-35:+40, -20:+20]`) được giữ tạm trong `vehicle_history[track_id]` và thử đẩy vào `core2_queue` cho tới khi hàng đợi còn chỗ, tránh mất sự kiện khi NPU Core 2 đang bận xử lý.

### 3.3. Nắn phẳng và OCR biển số
- Tính toán kích thước đầu ra chuẩn (`maxHeight`, `maxWidth`) bằng khoảng cách Euclid (`L2_norm`) giữa 4 góc biển số, sau đó thực hiện `cv2.warpPerspective`.
- Phân tách biển số dựa trên tỷ lệ khung hình:
  - `aspect_ratio > 2.4`: Biển 1 dòng (ô tô dài), đưa thẳng qua letterbox `48x320`.
  - `aspect_ratio <= 2.4`: Biển 2 dòng (xe máy / ô tô vuông), cắt đôi theo chiều cao với khoảng chừa `offset = 5%` quanh đường giữa (`mid`) trước khi OCR từng dòng và ghép bằng dấu `-`.

---

## 4. Báo cáo Huấn luyện & Đánh giá Mô hình (Model Training & Evaluation)

Trong kho lưu trữ hiện có kèm đầy đủ cấu hình huấn luyện (`args.yaml`), log kết quả (`results.csv`), biểu đồ đánh giá và trọng số `.pt` / `.onnx` cho 3 mô hình tự huấn luyện:

### 4.1. Bảng tổng hợp kết quả các mô hình

| Mô hình | Thư mục | Kiến trúc gốc | Input | Epochs | Precision | Recall | mAP@50 | mAP@50-95 | Trọng số có sẵn |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vehicle Detection** | [`vehicle detection/`](vehicle%20detection/) | `yolov8s.pt` | `640x640` | 100 | `0.9493` | `0.9454` | `0.9765` | `0.8980` | `vehicle.pt`, `last.pt` |
| **Traffic Light Detector** | [`traffic_light_detector3/`](traffic_light_detector3/) | `yolov8s.pt` | `640x640` | 100 | `0.9912` | `0.9796` | `0.9908` | `0.9334` | `best.pt`, `last.pt`, `best.onnx` |
| **Helmet Detector** | [`helmet/`](helmet/) | `helmet_5_1.pt` | `224x224` | 150 | `0.9230` | `0.9074` | `0.9419` | `0.6854` | `helmet.pt`, `last.pt`, `helmet.onnx` |

> *Ghi chú:* Các mô hình `fire.rknn`, `plate_fp.rknn` (YOLOv8-Pose) và `paddle_ocr.rknn` (PaddleOCR) được gọi lúc suy luận trên board RK3588 và hiện không đóng gói file `.rknn` nhị phân trong repository này.

### 4.2. Đánh giá chi tiết Traffic Light Detector ([`metrics.json`](traffic_light_detector3/eval_output/metrics.json))

| Lớp (Class) | Precision | Recall | F1-Score | AP@50 | AP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `red` | `0.9931` | `0.9837` | `0.9884` | `0.9945` | `0.9682` |
| `yellow` | `0.9944` | `0.9829` | `0.9886` | `0.9903` | `0.9313` |
| `green` | `0.9860` | `0.9723` | `0.9791` | `0.9876` | `0.9008` |
| **Trung bình (Mean)** | **`0.9912`** | **`0.9796`** | **`0.9854`** | **`0.9908`** | **`0.9334`** |

### 4.3. Phân tích sai số lượng tử hóa INT8 trên RKNN ([`error_analysis.txt`](error_analysis.txt))
File `error_analysis.txt` ghi nhận kết quả đánh giá sai số từng lớp (layer-by-layer) giữa giá trị *golden* (FP32) và *simulator* (INT8) khi chuyển đổi mô hình YOLOv8 sang RKNN:
- **Single-layer Cosine Similarity:** Duy trì ở mức rất cao (`> 0.995` ở hầu hết các lớp tích chập, bottleneck và head; các lớp cuối đạt `0.9995 – 0.9999`).
- **Entire-network Cumulative Cosine Similarity:** Giảm dần có kiểm soát qua mạng từ `1.0000` ở input xuống khoảng `0.939 – 0.996` ở các nhánh output `Sigmoid` / `Clip` cuối cùng, cho thấy mô hình giữ được độ tương đồng đặc trưng tốt sau khi lượng tử hóa INT8.

### 4.4. Biểu đồ huấn luyện có sẵn trong repo
- **Vehicle Detection:** [`results.png`](vehicle%20detection/results.png), [`confusion_matrix_normalized.png`](vehicle%20detection/confusion_matrix_normalized.png)
- **Traffic Light Detector:** [`results.png`](traffic_light_detector3/results.png), [`per_class_metrics.png`](traffic_light_detector3/eval_output/per_class_metrics.png), [`summary_radar.png`](traffic_light_detector3/eval_output/summary_radar.png)
- **Helmet Detector:** [`results.png`](helmet/results.png), [`confusion_matrix_normalized.png`](helmet/confusion_matrix_normalized.png)

---

## 5. Cấu trúc thư mục

```text
├── main_mp4_2.py                 # Pipeline chạy test trên file video MP4 + Flask MJPEG server
├── main_rtsp_2.py                # Pipeline chạy trực tiếp từ luồng camera RTSP + Flask MJPEG server
├── yolov8_utils.py               # Hậu xử lý YOLOv8 (DFL, cached grid, cv2 NMS), YOLOv8-Pose, CTC OCR
├── infer_flat_plate.py           # Script CLI kiểm thử nắn phẳng biển số với plate_fp.rknn
├── infer_ocr.py                  # Script CLI kiểm thử nhận dạng chữ biển số với paddle_ocr.rknn
├── error_analysis.txt            # Báo cáo sai số lượng tử hóa INT8 trên RKNN simulator
├── helmet/                       # Log huấn luyện, biểu đồ & trọng số (helmet.pt, helmet.onnx)
├── traffic_light_detector3/      # Log huấn luyện, eval_output/metrics.json & trọng số (best.pt, best.onnx)
├── vehicle detection/            # Log huấn luyện, biểu đồ & trọng số (vehicle.pt)
├── data/                         # Dữ liệu khung hình trích xuất (ignored trên Git)
├── violation_crops/              # Ảnh crop phương tiện vi phạm xuất ra (ignored trên Git)
├── flat_plates_debug/            # Ảnh biển số sau khi nắn phẳng (ignored trên Git)
├── ket qua/                      # Video ghi màn hình quá trình thử nghiệm (ignored trên Git)
└── video_kết quả/                # Video kết quả theo kịch bản: 2c1c, nga41, ngo, night1, rain (ignored)
```

---

## 6. Hướng dẫn sử dụng (Usage)

### Yêu cầu môi trường (trên board RK3588 / Linux ARM64)
- Python 3.8+
- `rknn-toolkit-lite2` (`rknnlite`)
- `opencv-python`, `numpy`, `flask`, `supervision`
- Chuẩn bị các file mô hình `.rknn` đặt cùng thư mục chạy: `vehicle.rknn`, `traffic_light.rknn`, `fire.rknn`, `helmet.rknn`, `plate_fp.rknn`, `paddle_ocr.rknn`.

### Chạy pipeline chính
```bash
# 1. Tạo file cấu hình biến môi trường cho RTSP (chỉ cần làm 1 lần)
cp .env.example .env
# Sau đó điền RTSP_URL thực tế vào file .env (file .env đã được đưa vào .gitignore)

# 2. Chế độ test video MP4 offline (cấu hình VIDEO_PATH và USE_TRAFFIC_LIGHT trong file)
python main_mp4_2.py

# 3. Chế độ camera trực tiếp RTSP (đọc RTSP_URL từ biến môi trường hoặc .env)
python main_rtsp_2.py
```
Sau khi khởi chạy, mở trình duyệt tại `http://<IP_THIET_BI>:5000` để xem luồng giám sát.

### Chạy công cụ kiểm thử rời
```bash
# Kiểm thử nắn phẳng biển số
python infer_flat_plate.py --model plate1.rknn --image sample_violation.jpg

# Kiểm thử OCR trên ảnh biển số đã nắn phẳng
python infer_ocr.py --model paddle_ocr.rknn --image flat_plate.jpg
```

---

## 7. Ghi chú kỹ thuật & Hướng cải tiến

Qua rà soát mã nguồn và dữ liệu đầu ra (`violation_crops/`), một số điểm cần lưu ý khi tiếp tục phát triển:
1. **Bảo mật thông tin RTSP:** `main_rtsp_2.py` đã tách `RTSP_URL` ra biến môi trường / file `.env` (kèm mẫu `.env.example` và đã chặn `.env` trong `.gitignore`) để tránh lộ `apiKey` khi đẩy code lên GitHub.
2. **Đồng bộ ngưỡng lọc ở `main_mp4_2.py`:** Hàm `yolov8_post_process` tại dòng 304 đang dùng `conf_threshold=0.65`, khiến đoạn fallback `if conf >= 0.45:` và `if c_name == 'bicycle' and conf < 0.65:` ở ngay phía dưới không được kích hoạt (khác với `main_rtsp_2.py` dùng `0.45`).
3. **Phân bổ nhân NPU cho OCR:** `rknn_ocr` trong `worker_core2_violation_handler` hiện đang khởi tạo trên `NPU_CORE_0` (chung nhân với `rknn_veh` của luồng chính). Có thể chuyển sang `NPU_CORE_2` hoặc `NPU_CORE_1_2` tùy tải thực tế để tránh tranh chấp tài nguyên trên Core 0.
4. **Nâng cao tỷ lệ đọc đúng biển số (`UNKNOWN` / thiếu ký tự):** Hiện hệ thống chỉ chụp 1 ảnh duy nhất tại frame kích hoạt (`total_frames == 5` hoặc tại frame cắt vạch đỏ) để chạy Pose + OCR. Việc tích lũy N frame rõ nhất theo `track_id` (dựa trên kích thước box và điểm confidence của Pose/OCR) rồi chọn kết quả bỏ phiếu sẽ cải thiện đáng kể độ chính xác nhận dạng biển số.
