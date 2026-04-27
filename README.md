# 🚗 Hệ Thống Cảnh Báo Va Chạm Phía Trước (FCW - Forward Collision Warning)

Dự án phát triển hệ thống Hỗ trợ Lái xe Tiên tiến (ADAS) tích hợp Trí tuệ Nhân tạo và Động học Phương tiện. Hệ thống được thiết kế để nhận diện phương tiện, ước lượng khoảng cách không gian 3D và phát cảnh báo Thời gian Va chạm (TTC) theo thời gian thực.

## 📋 Tổng quan Dự án
Dự án này thực hiện Benchmarking (So sánh và Đánh giá) 5 kiến trúc Object Detection khác nhau, kết hợp với lõi toán học xử lý tín hiệu để tìm ra giải pháp tối ưu nhất cho bài toán Cảnh báo va chạm:
1. **HOG + SVM** (Phương pháp Machine Learning truyền thống)
2. **Faster R-CNN** (Two-stage Deep Learning)
3. **SSD** (Single-stage Deep Learning)
4. **YOLO** (You Only Look Once)
5. **CenterNet** (Anchor-free Approach)

---

## 🏗 Cấu trúc Mã nguồn (Repository Structure)

Dự án được chia thành 4 phân hệ chính (Modules):
* `src/detection/`: Chứa mã nguồn huấn luyện và suy luận của 5 mô hình AI.
* `src/utils/`: Lõi Toán học (IPM, EMA Filter, Kinematics, Optical Flow).
* `src/evaluation/`: Hệ thống đánh giá Metrics (mAP, IoU, Distance MAE).
* `src/demo/`: Các demo để chạy thử hệ thống (Demo video, Demo môi trường NVIDIA Simulator).

---

## ⚙️ Hướng dẫn Cài đặt (Setup)

**1. Clone kho lưu trữ:**
```bash
git clone [https://github.com/YourOrganization/FCW_Project.git](https://github.com/YourOrganization/FCW_Project.git)
cd FCW_Project
```

**2. Thiết lập Môi trường (Nên dùng Conda):**
```bash
conda create -n fcw_env python=3.10
conda activate fcw_env
pip install -r requirements.txt
```

**3. Chuẩn bị Dữ liệu & Trọng số (QUAN TRỌNG):**
* **Dữ liệu KITTI:** Tải bộ dữ liệu KITTI 3D Object Detection và giải nén vào thư mục `data/kitti/`. 
* **Trọng số (Weights):** Do giới hạn dung lượng của GitHub, các file trọng số `.pth` / `.pt` / `.pkl` đã được chặn bởi `.gitignore`. Vui lòng tải các file Checkpoint từ [[Link Drive Checkpoints](https://drive.google.com/drive/folders/14u2SjceVLnOPQzuYY2k1_6poR58-ZIrD?usp=drive_link)] và đặt vào thư mục `checkpoints/`.

> 💡 **CHẠY THỬ NHANH (QUICK START):**
> Nếu bạn chỉ muốn chạy thử Demo ngay lập tức mà không cần tốn thời gian tải bộ dữ liệu KITTI khổng lồ hay tự huấn luyện lại mô hình, hãy làm theo 2 bước sau:
> 1. Tải toàn bộ file **Trọng số (Checkpoints)** tốt nhất của nhóm tại đây: [[Link Drive Checkpoints](https://drive.google.com/drive/folders/14u2SjceVLnOPQzuYY2k1_6poR58-ZIrD?usp=drive_link)] -> Giải nén vào thư mục `checkpoints/`.
> 2. Tải các **Video Demo mẫu** tại đây: [[Link Drive Video](https://drive.google.com/drive/folders/1CGqjy2Ghpw4ulalYIWmvCgy6Opx5AZT9?usp=drive_link)] -> Đặt vào thư mục `src/demo/demo_video/vid/`.
> 
> Sau đó, bạn có thể bỏ qua bước Train và nhảy thẳng xuống phần **Hướng dẫn Sử dụng** bên dưới để trải nghiệm thuật toán!

---

## 🚀 Hướng dẫn Sử dụng (How to Run)

Toàn bộ hệ thống được điều khiển qua file chạy chính `app.py` tại thư mục gốc.

**1. Chạy Đánh giá Metric (Benchmarking 5 Model):**
```bash
python app.py --mode evaluate --dataset data/kitti/testing
```

**2. Chạy Demo Offline trên Video (Tùy chọn Model):**
```bash
# Ví dụ: Chạy bằng mô hình CenterNet
python app.py --mode demo --model centernet --input res/inputs/test_video.mp4 --output res/outputs/full_system/result.mp4
```

**3. Chạy Demo Môi trường NVIDIA Simulator:**
```bash
python app.py --mode simulation --env nvidia
```

---

## 👥 Quy trình Làm việc Nhóm (Contribution Guidelines)

Để đảm bảo source code luôn sạch và không bị conflict, các thành viên tuân thủ quy tắc sau:

1. **Không PUSH Dữ liệu:** Tuyệt đối không push thư mục `data/` và file video dung lượng lớn lên GitHub.
2. **Giai đoạn 1 (Training):** Mỗi thành viên chỉ code và push code trong thư mục model được phân công của mình tại `src/detection/<tên_model>/`.
3. **Tuân thủ Interface:** Mọi file `detector.py` của các thành viên BẮT BUỘC phải kế thừa class từ `src/detection/base_detector.py` và trả về format Bounding Box thống nhất.

**Phân công nhiệm vụ (Tạm tính):**
* **Nguyễn Nhật Thành:** Huấn luyện HOG+SVM
* **Lê Thiện:** Huấn luyện Faster R-CNN
* **Nguyễn Hoàng Minh:** Huấn luyện SSD
* **Nguyễn Phước Thiện:** Huấn luyện YOLO
* **Trần Minh Thiện:** Huấn luyện CenterNet & Tích hợp Lõi Toán học / Simulator