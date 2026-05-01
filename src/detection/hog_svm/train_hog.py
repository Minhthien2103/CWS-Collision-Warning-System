import os
import glob
import random
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Siêu tham số
IMAGE_RESIZE = (128, 64)
IMG_DIR = os.path.join('data', 'kitti', 'training', 'image_2')
LABEL_DIR = os.path.join('data', 'kitti', 'training', 'label_2')

def extract_hog(img):
    img_resized = cv2.resize(img, IMAGE_RESIZE)
    return hog(img_resized, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm='L2-Hys', channel_axis=-1)

def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0: return 0.0
    aA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    aB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (aA + aB - inter)

def parse_kitti_label(label_path):
    car_boxes = []
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] == 'Car':
                xmin, ymin, xmax, ymax = map(float, data[4:8])
                car_boxes.append([int(xmin), int(ymin), int(xmax), int(ymax)])
    return car_boxes

def train():
    print("[Tiến trình] Khởi chạy trích xuất HOG...")
    hog_features, labels = [], []
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, '*.png')))

    for img_path in img_files:
        image = cv2.imread(img_path)
        if image is None: continue
        basename = os.path.basename(img_path).replace('.png', '.txt')
        label_path = os.path.join(LABEL_DIR, basename)
        if not os.path.exists(label_path): continue

        car_boxes = parse_kitti_label(label_path)
        height, width, _ = image.shape

        # Trích xuất mẫu Positive
        for box in car_boxes:
            xmin, ymin, xmax, ymax = box
            crop = image[ymin:ymax, xmin:xmax]
            if crop.shape[0] < 16 or crop.shape[1] < 16: continue
            hog_features.append(extract_hog(crop))
            labels.append(1)

        # Trích xuất mẫu Negative (Background)
        neg_count = 0
        for _ in range(30):
            if neg_count >= 3: break
            rx = random.randint(0, max(0, width - IMAGE_RESIZE[0]))
            ry = random.randint(0, max(0, height - IMAGE_RESIZE[1]))
            cand = [rx, ry, rx + IMAGE_RESIZE[0], ry + IMAGE_RESIZE[1]]
            
            if any(compute_iou(cand, b) > 0.3 for b in car_boxes): continue
            
            crop = image[ry:ry + IMAGE_RESIZE[1], rx:rx + IMAGE_RESIZE[0]]
            if crop.shape[0] != IMAGE_RESIZE[1] or crop.shape[1] != IMAGE_RESIZE[0]: continue
            hog_features.append(extract_hog(crop))
            labels.append(0)
            neg_count += 1

    X_data, y_label = np.array(hog_features), np.array(labels)
    print(f"Hoàn tất trích xuất! Ma trận X: {X_data.shape}")

    X_train, X_test, y_train, y_test = train_test_split(X_data, y_label, test_size=0.2, random_state=42)
    
    print("[Tiến trình] Đang huấn luyện mô hình Linear SVM...")
    svm_model = LinearSVC(C=1.0, max_iter=10000, dual=False)
    svm_model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, svm_model.predict(X_test))
    print(f"Độ chính xác trên tập kiểm thử: {accuracy * 100:.2f}%")

    model_path = os.path.join('data', 'kitti', 'svm_car_detector.pkl')
    joblib.dump(svm_model, model_path)
    print(f"Đã lưu mô hình tại: {model_path}")

if __name__ == "__main__":
    train()