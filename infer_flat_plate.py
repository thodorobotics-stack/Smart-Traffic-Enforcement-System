import cv2
import numpy as np
import argparse
from rknnlite.api import RKNNLite
from yolov8_utils import yolov8_post_process, post_process_pose

def L2_norm(dt_keypoints):
    """Tính toán kích thước khung hình chuẩn để nắn biển số"""
    pt_A = dt_keypoints[0] # Left Top
    pt_B = dt_keypoints[1] # Right Top
    pt_C = dt_keypoints[3] # Right Bottom
    pt_D = dt_keypoints[2] # Left Bottom

    width_AD = np.sqrt(((pt_A[0] - pt_D[0]) ** 2) + ((pt_A[1] - pt_D[1]) ** 2))
    width_BC = np.sqrt(((pt_B[0] - pt_C[0]) ** 2) + ((pt_B[1] - pt_C[1]) ** 2))
    maxWidth = max(int(width_AD), int(width_BC))

    height_AB = np.sqrt(((pt_A[0] - pt_B[0]) ** 2) + ((pt_A[1] - pt_B[1]) ** 2))
    height_CD = np.sqrt(((pt_C[0] - pt_D[0]) ** 2) + ((pt_C[1] - pt_D[1]) ** 2))
    maxHeight = max(int(height_AB), int(height_CD))

    return maxHeight, maxWidth

def get_flat_plate_rknn(image_path, model_path, output_path="flat_plate.jpg"):
    # 1. Load mô hình Pose trên NPU
    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0: print("Lỗi load model rknn"); return
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)

    input_image = cv2.imread(image_path)
    h, w = input_image.shape[:2]
    
    # 2. Tiền xử lý (Resize về 640x640 như lúc train)
    img_resized = cv2.resize(input_image, (640, 640))
    img_in = np.expand_dims(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB), 0)
    
    # 3. Inference
    outputs = rknn.inference(inputs=[img_in])
    print(outputs)
    print("----------------------------")
    print(len(outputs))
    
    # 4. Hậu xử lý (Sử dụng hàm post_process_pose trong yolov8_utils của bạn)
    _, _, k_p = post_process_pose(outputs, w, h, img_size=640, conf_threshold=0.40)
    
    if k_p is not None and len(k_p) > 0:
        dt_keypoints = k_p[0] # Lấy biển số rõ nhất
        
        # Thứ tự keypoints Pose: 0:TL, 1:TR, 2:BL, 3:BR (tùy vào cách bạn train)
        pts_src = np.array([dt_keypoints[0:2], dt_keypoints[3:5], dt_keypoints[9:11], dt_keypoints[6:8]], dtype=np.float32)
        
        maxHeight, maxWidth = L2_norm(pts_src)
        pts_dst = np.array([[0, 0], [maxWidth-1, 0], [maxWidth-1, maxHeight-1], [0, maxHeight-1]], dtype=np.float32)
        
        matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
        cropped_plate = cv2.warpPerspective(input_image, matrix, (maxWidth, maxHeight))
        
        cv2.imwrite(output_path, cropped_plate)
        print(f"-> Đã nắn phẳng biển số tại: {output_path}")
    else:
        print("-> Không tìm thấy keypoints!")

    rknn.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='File plate1.rknn')
    parser.add_argument('--image', type=str, required=True, help='Ảnh vi phạm')
    args = parser.parse_args()
    
    get_flat_plate_rknn(args.image, args.model)