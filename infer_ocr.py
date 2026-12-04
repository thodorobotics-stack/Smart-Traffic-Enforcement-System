import cv2
import numpy as np
import argparse
from rknnlite.api import RKNNLite

# Import hàm giải mã từ thư viện của bạn
from yolov8_utils import ocr_decode 

# Từ điển chuẩn từ hệ thống của bạn
OCR_CHAR_DICT = ['[blank]', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 
                 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'K', 'L', 'M', 'N', 
                 'P', 'S', 'T', 'U', 'V', 'X', 'Y', 'Z', '-', '.']

def convert_image_with_letterbox_ocr(img, dst_shape=(48, 320)):
    """Hàm thêm viền đen chuẩn xác cho mô hình PaddleOCR"""
    h, w = img.shape[:2]
    scale = min(dst_shape[1] / w, dst_shape[0] / h)
    nw, nh = int(w * scale), int(h * scale)
    nw -= nw % 4
    nh -= nh % 2
    resized = cv2.resize(img, (nw, nh))
    
    # Tạo nền đen và chèn ảnh đã resize vào góc trái
    canvas = np.zeros((dst_shape[0], dst_shape[1], 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas

def infer_ocr(image_path, model_path):
    # 1. Khởi tạo NPU (Dùng Core 2 như luồng vi phạm thực tế)
    rknn = RKNNLite()
    if rknn.load_rknn(model_path) != 0:
        print("Lỗi: Không thể load model OCR!")
        return
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_2)

    # 2. Đọc ảnh đã nắn phẳng
    img = cv2.imread(image_path)
    if img is None:
        print(f"Lỗi: Không tìm thấy ảnh tại {image_path}")
        return

    h, w = img.shape[:2]
    aspect_ratio = w / float(h)
    print(f"-> Kích thước ảnh: {w}x{h} (Tỷ lệ: {aspect_ratio:.2f})")

    # 3. Phân loại biển 1 dòng (dài) hay 2 dòng (vuông)
    img_to_ocr = []
    if aspect_ratio > 2.4:
        print("-> Nhận diện: Biển 1 dòng")
        img_to_ocr.append(img)
    else:
        print("-> Nhận diện: Biển 2 dòng")
        mid = h // 2
        img_to_ocr.append(img[:mid, :]) # Nửa trên
        img_to_ocr.append(img[mid:, :]) # Nửa dưới

    # 4. Suy luận NPU cho từng dòng
    plate_text_parts = []
    for i, line_img in enumerate(img_to_ocr):
        # Tiền xử lý Letterbox & chuyển màu RGB
        img_ocr_ready = convert_image_with_letterbox_ocr(line_img)
        img_in = np.expand_dims(cv2.cvtColor(img_ocr_ready, cv2.COLOR_BGR2RGB), 0)

        # Đẩy vào NPU
        out_ocr = rknn.inference(inputs=[img_in])

        # Giải mã CTC
        text_line = ocr_decode(np.squeeze(out_ocr[0]), OCR_CHAR_DICT)

        # Làm sạch chuỗi
        if text_line:
            clean_text = text_line.replace("-", "").replace(".", "").replace("_", "").strip()
            plate_text_parts.append(clean_text)
            print(f"   + Dòng {i+1} đọc được: {clean_text}")
        else:
            print(f"   + Dòng {i+1}: (Trống/Không đọc được)")

    # 5. Tổng hợp kết quả
    if len(plate_text_parts) > 0:
        final_plate = "-".join(plate_text_parts)
    else:
        final_plate = "UNKNOWN"

    print("========================================")
    print(f"🚀 KẾT QUẢ BIỂN SỐ: {final_plate}")
    print("========================================")

    rknn.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='paddle_ocr.rknn', help='Đường dẫn model OCR')
    parser.add_argument('--image', type=str, required=True, help='Đường dẫn ảnh flat_plate.jpg')
    args = parser.parse_args()
    
    infer_ocr(args.image, args.model)