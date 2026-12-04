import os, cv2, time, datetime, threading, queue
import numpy as np
from collections import deque
from flask import Flask, render_template_string, Response

from rknnlite.api import RKNNLite
import supervision as sv

# Import các hàm tiện ích từ file cục bộ yolov8_utils.py
from yolov8_utils import yolov8_post_process, post_process_pose, ocr_decode 

# Tối ưu hóa xử lý CPU đa nhân
cv2.setNumThreads(4)

# =====================================================================
# 1. CẤU HÌNH HỆ THỐNG VÀ GIAO DIỆN
# =====================================================================
USE_TRAFFIC_LIGHT = False  # Đổi thành False nếu camera không có cột đèn giao thông

STAGE1_CLASSES = ['motorbike', 'car', 'bus', 'truck', 'bicycle'] 
TL_CLASSES = ['red', 'yellow', 'green']  

OCR_CHAR_DICT = ['[blank]', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 
                 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'K', 'L', 'M', 'N', 
                 'P', 'S', 'T', 'U', 'V', 'X', 'Y', 'Z', '-', '.']

VEHICLE_COLORS = {
    'motorbike': (0, 255, 0),    
    'car': (255, 200, 50),       
    'bus': (0, 255, 255),        
    'truck': (255, 0, 255),      
    'bicycle': (255, 255, 0)     
}
VIOLATION_COLORS = {
    'RED_LIGHT': (0, 0, 255),    
    'NO_HELMET': (0, 140, 255),
    'RED+HELMET': (255, 0, 255) 
}

def _load_env_file(env_path=".env"):
    """Nạp các biến môi trường từ file .env cục bộ nếu chưa được thiết lập."""
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_env_file()

# ĐƯỜNG DẪN DỮ LIỆU ĐẦU VÀO LIVE RTSP (đọc từ biến môi trường hoặc file .env)
RTSP_URL = os.environ.get("RTSP_URL", "").strip()

SAVE_DIR = "violation_crops"
os.makedirs(SAVE_DIR, exist_ok=True)
FLAT_DIR = "flat_plates_debug"
os.makedirs(FLAT_DIR, exist_ok=True)

# TRẠNG THÁI TOÀN CỤC HỆ THỐNG
GLOBAL_STATE = {
    "traffic_light": "none",
    "tl_box": None,   
    "tl_conf": 0.0,   
    "fire_detected": False,
    "fire_boxes": [],
    "fire_confs": []
}

# TỌA ĐỘ 2 ĐƯỜNG RANH GIỚI NGẮM BẮN ẢO (X, Y) ĐÃ ĐƯỢC TINH CHỈNH
LINE_RED_PT1, LINE_RED_PT2 = (120, 750), (1990, 890)   # Line Đỏ (Vạch dừng ngã tư)
LINE_BLUE_PT1, LINE_BLUE_PT2 = (130, 800), (1830, 950) # Line Xanh (Vạch vào vùng ngắm)

frame_buffer = deque(maxlen=1)
display_frame = None
display_lock = threading.Lock()
history_lock = threading.Lock()

vehicle_history = {}
counts = {cls: 0 for cls in STAGE1_CLASSES}

violation_counts = {
    "RED_LIGHT": 0,
    "NO_HELMET": 0
}

# Hàng đợi Core 2 được cấp phát RAM lớn (maxsize=100) để chống mất vi phạm khi nghẽn NPU
core1_queue = queue.Queue(maxsize=2)  
core2_queue = queue.Queue(maxsize=100) 

app = Flask(__name__)
HTML_PAGE = """<!DOCTYPE html><html><head><title>HUST ITS - RK3588 LIVE RTSP</title>
<style>body { background-color: #1e1e1e; color: white; text-align: center; margin: 0; padding: 20px; font-family: sans-serif;}
h1 { color: #00ffcc; font-size: 24px; } img { border: 3px solid #00ffcc; border-radius: 10px; width: 100%; max-width: 1280px; }</style>
</head><body><h1>Hệ thống giám sát giao thông thông minh - Live RTSP</h1><img src="{{ url_for('video_feed') }}"></body></html>"""

# =====================================================================
# 2. CÁC HÀM TIỆN ÍCH HÌNH HỌC VÀ TIỀN XỬ LÝ
# =====================================================================
def letterbox_resize(img, target_size=224):
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    y_offset, x_offset = (target_size - new_h) // 2, (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

def camera_thread():
    safe_rtsp_log = RTSP_URL.split("?", 1)[0]
    print(f"🎬 Đang kết nối luồng RTSP: {safe_rtsp_log}")
    cap = cv2.VideoCapture(RTSP_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Ép chống delay cho camera thực tế
    
    while True:
        if not cap.isOpened():
            print("🚨 Mất kết nối RTSP. Đang thử lại sau 5 giây...")
            time.sleep(5)
            cap = cv2.VideoCapture(RTSP_URL)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue
            
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Rớt khung hình. Đang làm mới kết nối...")
            cap.release()
            continue
            
        frame_buffer.append(frame)
        time.sleep(0.02)

def L2_norm(dt_keypoints):
    pt_A, pt_B, pt_D, pt_C = dt_keypoints[0], dt_keypoints[1], dt_keypoints[2], dt_keypoints[3] 
    width_AD = np.sqrt(((pt_A[0] - pt_D[0]) ** 2) + ((pt_A[1] - pt_D[1]) ** 2))
    width_BC = np.sqrt(((pt_B[0] - pt_C[0]) ** 2) + ((pt_B[1] - pt_C[1]) ** 2))
    maxWidth = max(int(width_AD), int(width_BC))
    height_AB = np.sqrt(((pt_A[0] - pt_B[0]) ** 2) + ((pt_A[1] - pt_B[1]) ** 2))
    height_CD = np.sqrt(((pt_C[0] - pt_D[0]) ** 2) + ((pt_C[1] - pt_D[1]) ** 2))
    maxHeight = max(int(height_AB), int(height_CD))
    return maxHeight, maxWidth

def convert_image_with_letterbox_ocr(img, dst_shape=(48, 320)):
    h, w = img.shape[:2]
    scale = min(dst_shape[1] / w, dst_shape[0] / h)
    nw, nh = int(w * scale), int(h * scale)
    nw -= nw % 4
    nh -= nh % 2
    resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((dst_shape[0], dst_shape[1], 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas

def get_y_on_line(x, pt1, pt2):
    """Nội suy toán học đường xiên để lấy tọa độ Y chuẩn xác tại vị trí X của xe"""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 == x1: return y1
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)

# =====================================================================
# LUỒNG 1: QUAN SÁT TĨNH ĐÈN & LỬA (NPU CORE 1)
# =====================================================================
def worker_core1_static_monitor():
    rknn_fire = RKNNLite()
    rknn_fire.load_rknn('fire.rknn')
    rknn_fire.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
    
    rknn_tl = None
    if USE_TRAFFIC_LIGHT:
        rknn_tl = RKNNLite()
        rknn_tl.load_rknn('traffic_light.rknn')
        rknn_tl.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
    
    while True:
        if len(frame_buffer) == 0:
            time.sleep(0.01); continue
        frame = core1_queue.get()
        h, w = frame.shape[:2]
        img_resized = cv2.resize(frame, (640, 640))
        img_in = np.expand_dims(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB), 0)
        
        # Mô hình Đèn Giao thông
        if USE_TRAFFIC_LIGHT and rknn_tl is not None:
            tl_out = rknn_tl.inference(inputs=[img_in])
            b_tl, c_tl, s_tl = yolov8_post_process(tl_out, 640, w, h, 0.25, 0.45) 
            if c_tl is not None and len(c_tl) > 0:
                best_idx = np.argmax(s_tl)
                GLOBAL_STATE["traffic_light"] = TL_CLASSES[int(c_tl[best_idx])]
                GLOBAL_STATE["tl_box"] = b_tl[best_idx] 
                GLOBAL_STATE["tl_conf"] = float(s_tl[best_idx]) 
            else:
                GLOBAL_STATE["tl_box"] = None
                GLOBAL_STATE["tl_conf"] = 0.0
        else:
            GLOBAL_STATE["traffic_light"] = "none"
            
        # Mô hình Nhận diện Cháy
        fire_out = rknn_fire.inference(inputs=[img_in])
        b_f, c_f, s_f = yolov8_post_process(fire_out, 640, w, h, 0.3, 0.45)
        if c_f is not None and len(c_f) > 0:
            GLOBAL_STATE["fire_detected"] = True
            GLOBAL_STATE["fire_boxes"] = b_f
            GLOBAL_STATE["fire_confs"] = s_f
        else:
            GLOBAL_STATE["fire_detected"] = False
            GLOBAL_STATE["fire_boxes"] = []
            GLOBAL_STATE["fire_confs"] = []
            
        core1_queue.task_done()

# =====================================================================
# LUỒNG 2: CHUỖI XỬ LÝ VI PHẠM (NPU CORE 2 & CORE 0)
# =====================================================================
def worker_core2_violation_handler():
    global violation_counts
    rknn_helmet = RKNNLite()
    rknn_helmet.load_rknn('helmet.rknn')
    rknn_helmet.init_runtime(core_mask=RKNNLite.NPU_CORE_2)
    
    rknn_pose = RKNNLite()
    rknn_pose.load_rknn('plate_fp.rknn')
    rknn_pose.init_runtime(core_mask=RKNNLite.NPU_CORE_2)
    
    rknn_ocr = RKNNLite()
    rknn_ocr.load_rknn('paddle_ocr.rknn')
    rknn_ocr.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    
    while True:
        task = core2_queue.get()
        track_id, raw_crop, is_red_light, is_motorbike, frame_w, frame_h = task
        
        crop_img = raw_crop.copy()
        crop_h, crop_w = crop_img.shape[:2]
        violations_found = []
        
        if is_motorbike:
            img_stg2 = letterbox_resize(crop_img, target_size=224)
            out_helm = rknn_helmet.inference(inputs=[np.expand_dims(cv2.cvtColor(img_stg2, cv2.COLOR_BGR2RGB), 0)])
            b2, c2, s2 = yolov8_post_process(out_helm, 224, crop_w, crop_h, 0.30, 0.45)
            if c2 is not None and 1 in [int(x) for x in c2]:
                violations_found.append("NO_HELMET")
                
        if is_red_light:
            violations_found.append("RED_LIGHT")

        is_violation = len(violations_found) > 0
        violation_label, plate_text = "", "UNKNOWN"
        
        if is_violation:
            if "RED_LIGHT" in violations_found and "NO_HELMET" in violations_found: violation_label = "RED+HELMET"
            else: violation_label = violations_found[0] 
                
            img_pose = cv2.resize(crop_img, (640, 640))
            out_pose = rknn_pose.inference(inputs=[np.expand_dims(cv2.cvtColor(img_pose, cv2.COLOR_BGR2RGB), 0)])
            b_p, s_p, k_p = post_process_pose(out_pose, crop_w, crop_h, img_size=640, conf_threshold=0.35)
            
            if k_p is not None and len(k_p) > 0:
                best_plate_kpts = k_p[np.argmax(s_p)] 
                pts_src = np.array([best_plate_kpts[0:2], best_plate_kpts[3:5], best_plate_kpts[9:11], best_plate_kpts[6:8]], dtype=np.float32)
                maxHeight, maxWidth = L2_norm(pts_src)
                pts_dst = np.array([[0, 0], [maxWidth-1, 0], [maxWidth-1, maxHeight-1], [0, maxHeight-1]], dtype=np.float32)
                
                plate_warped = cv2.warpPerspective(crop_img, cv2.getPerspectiveTransform(pts_src, pts_dst), (maxWidth, maxHeight))
                cv2.imwrite(f"{FLAT_DIR}/flat_{violation_label}_{datetime.datetime.now().strftime('%H%M%S_%f')[:9]}_ID{track_id}.jpg", plate_warped)
                
                aspect_ratio = maxWidth / float(maxHeight) if maxHeight > 0 else 1.0
                if aspect_ratio > 2.4: img_to_ocr = [plate_warped]
                else:
                    mid, offset = maxHeight // 2, int(maxHeight * 0.05) 
                    img_to_ocr = [plate_warped[:max(0, mid - offset), :], plate_warped[min(maxHeight, mid + offset):, :]]
                
                plate_text_parts = []
                for line_img in img_to_ocr:
                    img_ocr_ready = convert_image_with_letterbox_ocr(line_img)
                    img_ocr_rgb = cv2.cvtColor(img_ocr_ready, cv2.COLOR_BGR2RGB)
                    try:
                        out_ocr = rknn_ocr.inference(inputs=[np.expand_dims(img_ocr_rgb, 0)])
                        if out_ocr is not None and len(out_ocr) > 0:
                            text_line = ocr_decode(np.squeeze(out_ocr[0]), OCR_CHAR_DICT)
                            if text_line: plate_text_parts.append(text_line.replace("-", "").replace(".", "").replace("_", "").strip())
                    except Exception: continue
                
                if len(plate_text_parts) > 0: plate_text = "-".join(plate_text_parts)

            with history_lock:
                if track_id in vehicle_history:
                    vehicle_history[track_id]["is_violator"] = True
                    vehicle_history[track_id]["violation_label"] = violation_label 
                    vehicle_history[track_id]["plate"] = plate_text
                    for v_type in violations_found: violation_counts[v_type] += 1
            
            cv2.imwrite(f"{SAVE_DIR}/{violation_label}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_ID{track_id}_{plate_text}.jpg", crop_img)
        core2_queue.task_done()

# =====================================================================
# LUỒNG CHÍNH: THEO DÕI XE & ĐIỀU PHỐI TRIPWIRE LŨY TIẾN (NPU CORE 0)
# =====================================================================
def main_inference_loop():
    global display_frame, vehicle_history, counts
    rknn_veh = RKNNLite()
    rknn_veh.load_rknn('vehicle.rknn')
    rknn_veh.init_runtime(core_mask=RKNNLite.NPU_CORE_0) 
    tracker = sv.ByteTrack(track_activation_threshold=0.45, lost_track_buffer=30)
    
    while len(frame_buffer) == 0: time.sleep(0.01)
    global_frame_count = 0 
    loop_time = time.time()

    while True:
        try: frame = frame_buffer.pop()
        except IndexError: time.sleep(0.005); continue
        
        global_frame_count += 1 
        h, w = frame.shape[:2]
        clean_frame, out_frame = frame.copy(), frame.copy()
        
        if global_frame_count % 10 == 0 and not core1_queue.full(): core1_queue.put(frame.copy())
        
        img_in = np.expand_dims(cv2.cvtColor(cv2.resize(frame, (640, 640)), cv2.COLOR_BGR2RGB), 0)
        out_veh = rknn_veh.inference(inputs=[img_in])
        boxes, classes, scores = yolov8_post_process(out_veh, 640, w, h, 0.45, 0.45)
        
        raw_detections = []
        if boxes is not None:
            for box, cls_id, conf in zip(boxes, classes, scores):
                c_name = STAGE1_CLASSES[int(cls_id)] if int(cls_id) < len(STAGE1_CLASSES) else "unknown"
                if conf >= 0.45:
                    x1, y1, x2, y2 = map(int, box)
                    if c_name == 'bicycle' and conf < 0.65:
                        c_name = 'motorbike'
                    raw_detections.append(([x1, y1, x2 - x1, y2 - y1], conf, c_name))

        if len(raw_detections) > 0:
            xyxy = np.array([[d[0][0], d[0][1], d[0][0]+d[0][2], d[0][1]+d[0][3]] for d in raw_detections], dtype=np.float32)
            confidence = np.array([d[1] for d in raw_detections], dtype=np.float32)
            c_id = np.arange(len(raw_detections), dtype=np.int32)
            tracked_dets = tracker.update_with_detections(sv.Detections(xyxy=xyxy, confidence=confidence, class_id=c_id, data={"status": [d[2] for d in raw_detections]}))
        else: tracked_dets = []

        if len(tracked_dets) > 0 and hasattr(tracked_dets, 'tracker_id') and tracked_dets.tracker_id is not None:
            for i in range(len(tracked_dets)):
                x1, y1, x2, y2 = map(int, tracked_dets.xyxy[i])
                track_id = int(tracked_dets.tracker_id[i])
                
                raw_class = tracked_dets.data["status"][i]
                current_conf = float(tracked_dets.confidence[i]) if tracked_dets.confidence is not None else 0.0
                
                x_center = x1 + (x2 - x1) / 2
                current_y_center = y2
                box_area = (x2 - x1) * (y2 - y1)
                
                with history_lock:
                    if track_id not in vehicle_history:
                        vehicle_history[track_id] = {
                            "total_frames": 0, "counted": False, "violation_pushed": False, 
                            "is_violator": False, "prev_y": current_y_center, "direction": "unknown",
                            "passed_blue": False, "passed_red": False,
                            "started_below_blue": False, "started_below_red": False,
                            "class_votes": {},
                            "needs_push": False
                        }
                    
                    hist = vehicle_history[track_id]
                    hist["total_frames"] += 1
                    hist["last_seen"] = global_frame_count
                    hist["last_conf"] = current_conf 
                    
                    # --- THUẬT TOÁN 1: BỎ PHIẾU LỊCH SỬ CHỐNG FLICKERING NHÃN ---
                    hist["class_votes"][raw_class] = hist["class_votes"].get(raw_class, 0) + 1
                    c_class = max(hist["class_votes"], key=hist["class_votes"].get)
                    
                    if hist["total_frames"] > 1:
                        if current_y_center < hist["prev_y"]: hist["direction"] = "going_up" 
                        elif current_y_center > hist["prev_y"]: hist["direction"] = "going_down" 

                    # --- THUẬT TOÁN 2: ĐẾM LƯU LƯỢNG XE ĐỘC LẬP THEO DIỆN TÍCH ---
                    if not hist["counted"] and box_area > 13000:
                        counts[c_class] += 1
                        hist["counted"] = True

                    # --- THUẬT TOÁN 3: LƯỚI BẮT VI PHẠM (GIAO CẮT THỰC TẾ) & ĐỔI UI TỨC THÌ ---
                    trigger_push = False
                    is_red = False
                    is_moto = (c_class == 'motorbike')

                    if USE_TRAFFIC_LIGHT:
                        y_blue = get_y_on_line(x_center, LINE_BLUE_PT1, LINE_BLUE_PT2)
                        y_red = get_y_on_line(x_center, LINE_RED_PT1, LINE_RED_PT2)
                        
                        if hist["total_frames"] == 1:
                            if current_y_center > y_blue: hist["started_below_blue"] = True
                            if current_y_center > y_red: hist["started_below_red"] = True

                        if hist["prev_y"] > y_blue and current_y_center <= y_blue:
                            hist["passed_blue"] = True
                            
                        if hist["prev_y"] > y_red and current_y_center <= y_red:
                            if not hist["passed_red"]:
                                hist["passed_red"] = True
                                
                                if hist["passed_blue"] or hist["started_below_red"]:
                                    if GLOBAL_STATE["traffic_light"] == "red":
                                        is_red = True
                                        trigger_push = True
                                        # UI ĐỔI ĐỎ NGAY LẬP TỨC (Không độ trễ)
                                        hist["is_violator"] = True
                                        hist["violation_label"] = "RED_LIGHT"
                                    elif is_moto:
                                        trigger_push = True
                    else:
                        if is_moto and hist["total_frames"] == 5:
                            trigger_push = True

                    hist["prev_y"] = current_y_center
                    
                    # --- CƠ CHẾ GHI NỢ KHUNG HÌNH CHỐNG MẤT DỮ LIỆU ---
                    if trigger_push:
                        hist["needs_push"] = True
                        hist["is_red_violation"] = is_red
                        hist["is_moto_violation"] = is_moto
                        hist["saved_crop"] = np.ascontiguousarray(clean_frame[max(0, int(y1)-35):min(h, int(y2+40)), max(0, int(x1)-20):min(w, int(x2+20))].copy())
                    
                    # Cố gắng đẩy vào Core 2 liên tục cho đến khi luồng rảnh
                    if hist.get("needs_push") and not hist["violation_pushed"]:
                        if hist.get("saved_crop") is not None and hist["saved_crop"].size > 0:
                            if not core2_queue.full():
                                core2_queue.put_nowait((track_id, hist["saved_crop"], hist["is_red_violation"], hist["is_moto_violation"], w, h))
                                hist["violation_pushed"] = True
                                hist["needs_push"] = False
                                del hist["saved_crop"] # Giải phóng RAM ngay khi đẩy thành công

                # UI RENDERING Bounding Box
                if hist["total_frames"] >= 3:
                    conf_str = f"{hist.get('last_conf', 0.0):.2f}"
                    if hist.get("is_violator"):
                        vio_type_label = hist.get("violation_label", "RED_LIGHT")
                        color = VIOLATION_COLORS.get(vio_type_label, (0, 0, 255)) 
                        label = f"{vio_type_label} {conf_str} ID:{track_id}"
                    else:
                        color = VEHICLE_COLORS.get(c_class, (255, 255, 255)) 
                        label = f"{c_class} {conf_str} ID:{track_id}"
                    
                    cv2.rectangle(out_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    text_y = max(0, int(y1) - 8)
                    cv2.putText(out_frame, label, (int(x1), text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4) 
                    cv2.putText(out_frame, label, (int(x1), text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)     

        if global_frame_count % 150 == 0:
            with history_lock:
                stale_ids = [tid for tid, data in vehicle_history.items() if (global_frame_count - data.get("last_seen", 0)) > 30]
                for tid in stale_ids: del vehicle_history[tid]

        if global_frame_count % 10 == 0:
            print(f"📡 NPU FPS: {10 / (time.time() - loop_time):.1f} | Đèn: {GLOBAL_STATE['traffic_light'].upper()} | Vios: {sum(violation_counts.values())} | Q: {core2_queue.qsize()}  ", end='\r')
            loop_time = time.time()

        # VẼ ĐƯỜNG NGẮM LÊN MÀN HÌNH UI
        if USE_TRAFFIC_LIGHT:
            cv2.line(out_frame, LINE_BLUE_PT1, LINE_BLUE_PT2, (255, 255, 0), 3) 
            cv2.line(out_frame, LINE_RED_PT1, LINE_RED_PT2, (0, 0, 255), 3)     
            
            if GLOBAL_STATE.get("tl_box") is not None:
                tx1, ty1, tx2, ty2 = map(int, GLOBAL_STATE["tl_box"])
                tl_color = (0, 0, 255) if GLOBAL_STATE["traffic_light"] == 'red' else ((0, 255, 255) if GLOBAL_STATE["traffic_light"] == 'yellow' else (0, 255, 0))
                cv2.rectangle(out_frame, (tx1, ty1), (tx2, ty2), tl_color, 2)
                cv2.putText(out_frame, f"{GLOBAL_STATE['traffic_light'].upper()} {GLOBAL_STATE['tl_conf']:.2f}", (tx1, max(0, ty1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tl_color, 2)

        # TRỰC QUAN HÓA BOX CẢNH BÁO CHÁY
        if GLOBAL_STATE["fire_detected"]:
            for f_box, f_conf in zip(GLOBAL_STATE["fire_boxes"], GLOBAL_STATE["fire_confs"]):
                fx1, fy1, fx2, fy2 = map(int, f_box)
                cv2.rectangle(out_frame, (fx1, fy1), (fx2, fy2), (0, 140, 255), 3)
                cv2.putText(out_frame, f"FIRE {float(f_conf):.2f}", (fx1, max(0, fy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

        # BẢNG THỐNG KÊ GIAO DIỆN DASHBOARD
        cv2.rectangle(out_frame, (10, 10), (320, 360), (0, 0, 0), -1) 
        if USE_TRAFFIC_LIGHT:
            light_color = (0, 0, 255) if GLOBAL_STATE['traffic_light'] == "red" else (0, 255, 0)
            cv2.putText(out_frame, f"LIGHT: {GLOBAL_STATE['traffic_light'].upper()}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, light_color, 2)
        else:
            cv2.putText(out_frame, "LIGHT: DISABLED", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
            
        if GLOBAL_STATE["fire_detected"]:
            if global_frame_count % 10 < 5:
                cv2.putText(out_frame, "!!! FIRE WARNING !!!", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        y_off = 120
        for cls_name in STAGE1_CLASSES:
            cv2.putText(out_frame, f"{cls_name.upper()}: {counts[cls_name]}", (20, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, VEHICLE_COLORS.get(cls_name, (255, 255, 255)), 2)
            y_off += 30
        y_off += 10
        cv2.putText(out_frame, "--- VIOLATIONS ---", (20, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_off += 30
        for vio_name, v_count in violation_counts.items():
            cv2.putText(out_frame, f"{vio_name}: {v_count}", (20, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, VIOLATION_COLORS.get(vio_name, (0, 0, 255)), 2)
            y_off += 30

        with display_lock: display_frame = out_frame 

# =====================================================================
# FLASK STREAM SERVER
# =====================================================================
def generate_web_stream():
    global display_frame
    while True:
        local_frame = None
        with display_lock:
            if display_frame is not None: local_frame = display_frame 
        if local_frame is not None:
            ret, buffer = cv2.imencode('.jpg', cv2.resize(local_frame, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret: yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04) 

@app.route('/')
def index(): return render_template_string(HTML_PAGE)
@app.route('/video_feed')
def video_feed(): return Response(generate_web_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    if not RTSP_URL:
        raise RuntimeError("Thiếu biến môi trường RTSP_URL. Hãy cấu hình trong file .env (tham khảo .env.example) hoặc export RTSP_URL.")
    print("\n==================================================================")
    print(" HUST ITS - CHẾ ĐỘ LIVE RTSP CAMERA (FULL FEATURES)")
    print("==================================================================\n")
    threading.Thread(target=camera_thread, daemon=True).start()
    threading.Thread(target=worker_core1_static_monitor, daemon=True).start()
    threading.Thread(target=worker_core2_violation_handler, daemon=True).start()
    threading.Thread(target=main_inference_loop, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)