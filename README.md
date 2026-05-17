# 🚗 Hệ Thống Cảnh Báo Va Chạm Phía Trước (FCW - Forward Collision Warning)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Dự án phát triển hệ thống Hỗ trợ Lái xe Tiên tiến (ADAS) tích hợp Trí tuệ Nhân tạo và Động học Phương tiện. Hệ thống được thiết kế để nhận diện phương tiện, ước lượng khoảng cách không gian 3D và phát cảnh báo Thời gian Va chạm (TTC) theo thời gian thực hoàn toàn từ dữ liệu Camera đơn (Monocular Camera).

## 📋 Tổng quan Dự án
Dự án này thực hiện Benchmarking (So sánh và Đánh giá) 5 kiến trúc Object Detection khác nhau, kết hợp với lõi toán học xử lý tín hiệu để tìm ra giải pháp tối ưu nhất cho bài toán Cảnh báo va chạm:
1. **CenterNet** (Anchor-free Approach) - *Mô hình tối ưu nhất được chọn*
2. **YOLOv8** (You Only Look Once)
3. **Faster R-CNN** (Two-stage Deep Learning)
4. **SSD** (Single-stage Deep Learning)
5. **HOG + SVM** (Phương pháp Machine Learning truyền thống)

---

## 🏗 Cấu trúc Mã nguồn (Repository Structure)

Dự án được chia thành 4 phân hệ chính (Modules):
* `src/detection/`: Chứa mã nguồn kiến trúc, tiền xử lý và huấn luyện của 5 mô hình AI.
* `src/utils/`: Lõi Toán học và Động học (SORT Tracking, Monocular Depth Estimation qua IPM, Ego-Motion bằng Optical Flow, TTC Kinematics).
* `src/evaluation/`: Hệ thống đánh giá Metrics toàn diện (mAP, mIoU, Distance MAE).
* `src/demo/`: Các pipeline chạy thử nghiệm hệ thống (Offline Video Inference).

Các file thực thi chính:
* `app.py`: Giao diện dòng lệnh (CLI) để chạy đánh giá và suy luận video.
* `app_2.py`: Giao diện Web trực quan (Web UI) xây dựng bằng Streamlit.

---

## ⚙️ Hướng dẫn Cài đặt (Setup)

**1. Clone kho lưu trữ:**
```bash
git clone https://github.com/YourOrganization/FCW_Project.git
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
> 2. Tải các **Video Demo mẫu** tại đây: [[Link Drive Video](https://drive.google.com/drive/folders/1CGqjy2Ghpw4ulalYIWmvCgy6Opx5AZT9?usp=drive_link)]
> 
> Sau đó, bạn có thể nhảy thẳng xuống phần **Hướng dẫn Sử dụng** bên dưới và mở Giao diện Web để trải nghiệm thuật toán!

---

## 🚀 Hướng dẫn Sử dụng (How to Run)

Bạn có thể chạy hệ thống qua Giao diện Web thân thiện hoặc qua Dòng lệnh.

**1. Chạy Giao diện Web trực quan (Khuyên dùng):**
Ứng dụng Web xây dựng bằng Streamlit cho phép upload video, chọn model, cấu hình thông số và xem trực tiếp quá trình xử lý.
```bash
streamlit run app_2.py
```

SSD note: de chay model `ssd` trong Streamlit, dat checkpoint tot nhat tai `checkpoints/ssd/ssd_torchvision_best.pth`. File checkpoint `.pth` khong duoc commit len GitHub do gioi han dung luong.

**2. Chạy Đánh giá Metric (Benchmarking 5 Model) qua CLI:**
Dùng để tính toán các chỉ số mAP, mIoU, và Distance MAE trên tập validation.
```bash
python app.py --mode evaluate --dataset data/kitti/testing
```

**3. Chạy Demo Video qua CLI:**
Chạy thuật toán trên một video đầu vào và xuất ra video kết quả có vẽ bounding box và cảnh báo.
```bash
# Ví dụ: Chạy bằng mô hình CenterNet
python app.py --mode demo --model centernet --input res/inputs/test_video.mp4 --output res/outputs/result.mp4 --conf 0.3
```

---

## 👥 Quy trình Làm việc Nhóm (Contribution Guidelines)

Để đảm bảo source code luôn sạch và không bị conflict, các thành viên tuân thủ quy tắc sau:

1. **Không PUSH Dữ liệu:** Tuyệt đối không push thư mục `data/` và file video dung lượng lớn lên GitHub.
2. **Giai đoạn 1 (Training):** Mỗi thành viên chỉ code và push code trong thư mục model được phân công của mình tại `src/detection/<tên_model>/`.
3. **Tuân thủ Interface:** Mọi file `detector.py` của các thành viên BẮT BUỘC phải kế thừa class từ `src/detection/base_detector.py` và trả về format Bounding Box thống nhất `[N, 6]`.

**Phân công nhiệm vụ:**
* **Nguyễn Nhật Thành:** Huấn luyện HOG+SVM
* **Lê Thiện:** Huấn luyện Faster R-CNN
* **Nguyễn Hoàng Minh:** Huấn luyện SSD
* **Nguyễn Phước Thiện:** Huấn luyện YOLOv8
* **Trần Minh Thiện:** Huấn luyện CenterNet, Tích hợp Lõi Toán học Động học (Tracking, IPM Depth, Ego-Motion, TTC), Thiết kế Giao diện Streamlit và Báo cáo tổng thể.
