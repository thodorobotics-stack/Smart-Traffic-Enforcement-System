
import numpy as np
import cv2

# =====================================================================
# KHỞI TẠO BỘ NHỚ ĐỆM (CACHE) TOÀN CỤC
# Tránh việc CPU phải tạo lại lưới ma trận ở mỗi khung hình video
# =====================================================================
_GRID_CACHE = {}
_DFL_CACHE = {}

def filter_boxes(boxes, box_confidences, box_class_probs, conf_threshold):
    box_confidences = box_confidences.reshape(-1)
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    
    _class_pos = np.where(class_max_score * box_confidences >= conf_threshold)
    scores = (class_max_score * box_confidences)[_class_pos]
    
    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    return boxes, classes, scores

def nms_boxes_cv2(boxes, scores, iou_threshold):
    """
    Sử dụng NMS của OpenCV (viết bằng C++) thay vì vòng lặp Python thuần.
    Tốc độ xử lý nhanh gấp 5-10 lần khi có hiện tượng kẹt xe đông đúc.
    """
    if len(boxes) == 0:
        return np.array([])
    
    # Chuyển đổi định dạng hộp từ [x1, y1, x2, y2] sang [x, y, w, h] cho OpenCV
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    boxes_xywh = np.stack([x, y, w, h], axis=1).tolist()
    
    # NMS siêu tốc bằng C++
    keep_indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), 0.0, iou_threshold)
    
    if len(keep_indices) > 0:
        return keep_indices.flatten()
    return np.array([])

def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    
    e_y = np.exp(y - np.max(y, axis=2, keepdims=True))
    y = e_y / np.sum(e_y, axis=2, keepdims=True)
    
    # Kỹ thuật Caching: Chỉ tạo ma trận acc_matrix đúng 1 lần duy nhất lúc khởi động
    if mc not in _DFL_CACHE:
        _DFL_CACHE[mc] = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
        
    y = np.sum(y * _DFL_CACHE[mc], axis=2)
    return y

def box_process(position, img_size):
    grid_h, grid_w = position.shape[2:4]
    cache_key = (grid_h, grid_w, img_size)
    
    if cache_key not in _GRID_CACHE:
        col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
        col = col.reshape(1, 1, grid_h, grid_w)
        row = row.reshape(1, 1, grid_h, grid_w)
        grid = np.concatenate((col, row), axis=1)
        stride = np.array([img_size // grid_h, img_size // grid_w]).reshape(1, 2, 1, 1)
        _GRID_CACHE[cache_key] = (grid, stride)
    else:
        grid, stride = _GRID_CACHE[cache_key]
    
    position = dfl(position)
    box_xy  = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)
    return xyxy

def yolov8_post_process(input_data, img_size, orig_w, orig_h, conf_threshold=0.35, iou_threshold=0.45):
    boxes, scores, classes_conf = [], [], []
    default_branch = 3
    pair_per_branch = len(input_data) // default_branch
    
    for i in range(default_branch):
        boxes.append(box_process(input_data[pair_per_branch * i], img_size))
        classes_conf.append(input_data[pair_per_branch * i + 1])
        scores.append(np.ones_like(input_data[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))
        
    def sp_flatten(_in):
        ch = _in.shape[1]
        _in = _in.transpose(0, 2, 3, 1)
        return _in.reshape(-1, ch)
        
    boxes = [sp_flatten(_v) for _v in boxes]
    classes_conf = [sp_flatten(_v) for _v in classes_conf]
    scores = [sp_flatten(_v) for _v in scores]
    
    boxes = np.concatenate(boxes)
    classes_conf = np.concatenate(classes_conf)
    scores = np.concatenate(scores)
    
    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf, conf_threshold)
    
    if len(boxes) > 0:
        boxes[:, 0] = boxes[:, 0] * (orig_w / img_size)
        boxes[:, 1] = boxes[:, 1] * (orig_h / img_size)
        boxes[:, 2] = boxes[:, 2] * (orig_w / img_size)
        boxes[:, 3] = boxes[:, 3] * (orig_h / img_size)
        
        # Gọi hàm NMS siêu tốc từ thư viện OpenCV
        keep = nms_boxes_cv2(boxes, scores, iou_threshold)
        return boxes[keep], classes[keep], scores[keep]
    else:
        return None, None, None
# =====================================================================
# BỔ SUNG 1: HÀM HẬU XỬ LÝ CHO YOLOV8-POSE (TÌM 4 GÓC BIỂN SỐ)
# =====================================================================
def post_process_pose(outputs, orig_w, orig_h, img_size=640, conf_threshold=0.5, iou_threshold=0.45):
    """Giải mã mảng [1, 17, 8400] từ Model YOLOv8-Pose"""
    predictions = np.squeeze(outputs[0]) 
    if predictions.shape[0] == 17:
        predictions = predictions.T
    
    scores = predictions[:, 4]
    valid_indices = np.where(scores > conf_threshold)[0]
    
    if len(valid_indices) == 0:
        return None, None, None
        
    valid_predictions = predictions[valid_indices]
    valid_scores = scores[valid_indices]
    
    cx, cy, w, h = valid_predictions[:, 0], valid_predictions[:, 1], valid_predictions[:, 2], valid_predictions[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    
    scale_x, scale_y = orig_w / img_size, orig_h / img_size
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y
    
    keypoints = valid_predictions[:, 5:17]
    for i in range(4):
        keypoints[:, i*3] *= scale_x     
        keypoints[:, i*3 + 1] *= scale_y 
    
    keep = nms_boxes_cv2(boxes, valid_scores, iou_threshold)
    if len(keep) > 0:
        return boxes[keep], valid_scores[keep], keypoints[keep]
    return None, None, None

# =====================================================================
# BỔ SUNG 2: HÀM GIẢI MÃ PADDLE OCR (CTC DECODE)
# =====================================================================
def ocr_decode(predictions, character_dict):
    """
    Giải mã mảng [40, 35] từ NPU thành chuỗi text.
    character_dict: Danh sách ký tự cấu hình lúc train.
    """
    preds_idx = np.argmax(predictions, axis=-1)
    result_text = ""
    previous_idx = -1
    
    for idx in preds_idx:
        # Bỏ qua Blank (thường là index 0) và bỏ qua ký tự trùng lặp liên tiếp
        if idx != 0 and idx != previous_idx:
            if idx < len(character_dict):
                result_text += character_dict[idx]
        previous_idx = idx
        
    return result_text