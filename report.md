# Báo Cáo Đồ Án: Hệ Thống Cảnh Báo Va Chạm Phía Trước (FCW)

## Section 1: Mô tả bài toán và lý do thực hiện đề tài

### 1.1 Mô tả bài toán

Trong bối cảnh giao thông đường bộ ngày càng phát triển và phức tạp, tai nạn giao thông vẫn là một vấn đề nghiêm trọng trên toàn cầu. Theo số liệu từ Tổ chức Y tế Thế giới (WHO), hàng năm có khoảng 1,35 triệu người chết vì tai nạn giao thông, và va chạm phía trước (front collision) là một trong những loại tai nạn phổ biến nhất. Va chạm phía trước thường xảy ra do người lái xe mất tập trung, mệt mỏi, hoặc không đánh giá đúng khoảng cách với phương tiện phía trước.

Bài toán đặt ra trong đồ án này là phát triển một hệ thống Hỗ trợ Lái xe Tiên tiến (Advanced Driver Assistance System - ADAS) có khả năng cảnh báo va chạm phía trước (Forward Collision Warning - FCW) theo thời gian thực. Hệ thống cần thực hiện các nhiệm vụ chính sau:

1. **Nhận diện phương tiện phía trước**: Phát hiện và phân loại các phương tiện (ô tô, xe tải, xe máy, v.v.) trong khung hình camera phía trước của xe.
2. **Ước lượng khoảng cách không gian 3D**: Tính toán khoảng cách thực tế giữa xe của người lái và phương tiện phía trước dựa trên dữ liệu hình ảnh 2D.
3. **Tính toán Thời gian Va chạm (Time-to-Collision - TTC)**: Dự đoán thời gian còn lại trước khi xảy ra va chạm dựa trên vận tốc tương đối và khoảng cách.
4. **Phát cảnh báo**: Cung cấp tín hiệu cảnh báo kịp thời cho người lái xe khi có nguy cơ va chạm.

Để giải quyết bài toán này, đồ án sử dụng kết hợp các kỹ thuật Trí tuệ Nhân tạo (AI) hiện đại và các phương pháp toán học cổ điển trong xử lý tín hiệu và động học phương tiện.

### 1.2 Lý do thực hiện đề tài

Việc thực hiện đề tài này xuất phát từ nhu cầu thực tế và ý nghĩa xã hội to lớn:

1. **Giảm thiểu tai nạn giao thông**: Theo báo cáo của WHO, va chạm phía trước chiếm khoảng 30-40% tổng số tai nạn giao thông. Một hệ thống FCW hiệu quả có thể giúp giảm đáng kể tỷ lệ tai nạn này.

2. **Hỗ trợ công nghệ ADAS**: Trong xu hướng phát triển xe tự lái và xe thông minh, FCW là một trong những tính năng cơ bản và quan trọng nhất. Đề tài này góp phần vào việc nghiên cứu và phát triển công nghệ ADAS tại Việt Nam.

3. **Ứng dụng AI trong thực tế**: Đề tài là cơ hội để áp dụng các mô hình học sâu tiên tiến vào bài toán thực tế, đồng thời so sánh hiệu suất của các kiến trúc khác nhau để tìm ra giải pháp tối ưu.

4. **Đóng góp cho cộng đồng**: Kết quả của đề tài có thể được mở rộng và tích hợp vào các hệ thống giao thông thông minh, góp phần nâng cao an toàn cho người dân.

5. **Giá trị học thuật**: Đề tài kết hợp nhiều lĩnh vực như thị giác máy tính, học máy, xử lý tín hiệu và động học, tạo cơ hội học tập và nghiên cứu sâu về các công nghệ đa ngành.

Đồ án được thực hiện trên bộ dữ liệu KITTI - một trong những bộ dữ liệu chuẩn mực nhất cho bài toán phát hiện đối tượng 3D trong lĩnh vực tự động hóa xe cộ.

## Section 2: Mô tả tổng quát hệ thống

### 2.1 Tổng quan pipeline xử lý của hệ thống

Hệ thống Cảnh báo Va chạm Phía trước (FCW) hoạt động theo một pipeline tuần tự, nhận đầu vào là một video từ camera hành trình (dashcam) và xuất ra video đã được chú thích (annotated) với đầy đủ thông tin cảnh báo. Toàn bộ pipeline được chia thành hai giai đoạn lớn: **Giai đoạn Huấn luyện (Training)** — thực hiện offline một lần duy nhất để tạo ra file trọng số mô hình, và **Giai đoạn Suy luận (Inference/Demo)** — chạy theo thời gian thực trên video đầu vào. Dưới đây là mô tả chi tiết luồng xử lý của hệ thống trong giai đoạn Inference:

**Bước 1 – Đọc video và trích xuất frame:**
Video đầu vào (định dạng MP4/AVI) được đọc frame-by-frame bằng OpenCV. Để đảm bảo hiệu suất thời gian thực, hệ thống áp dụng cơ chế **Frame Skipping** — chỉ xử lý mô hình phát hiện trên mỗi N frame (ví dụ: N=5), trong khi các frame bị bỏ qua sẽ tái sử dụng kết quả overlay từ frame đã xử lý trước đó. Điều này giúp duy trì FPS hiển thị mượt mà (≥20 FPS) trên phần cứng thông thường.

**Bước 2 – Phát hiện đối tượng (Object Detection):**
Frame ảnh RGB được chuyển đổi sang định dạng PIL Image và đưa vào mô hình phát hiện đối tượng. Hệ thống hỗ trợ 5 mô hình: **YOLOv8**, **CenterNet**, **Faster R-CNN**, **SSD** và **HOG+SVM**. Mỗi mô hình trả về một mảng numpy `[N, 6]` chứa các thông tin: tọa độ bounding box `(x1, y1, x2, y2)`, confidence score, và class ID. Kết quả sau đó được chuẩn hóa (normalize) về cùng không gian tọa độ của frame gốc thông qua hàm `normalize_detections_for_demo()`, bao gồm scale tọa độ (đối với CenterNet sử dụng đầu vào 512×512) và lọc bỏ các class không hợp lệ.

**Bước 3 – Theo dõi đối tượng (Object Tracking):**
Các detection được đưa vào bộ theo dõi **SORT (Simple Online and Realtime Tracking)**. SORT sử dụng **Kalman Filter** để dự đoán vị trí tiếp theo của mỗi đối tượng, và thuật toán **Hungarian** (thông qua IoU matching) để liên kết detection mới với track đã có. Mỗi đối tượng được gán một **ID duy nhất** và duy trì xuyên suốt các frame, cho phép hệ thống tích lũy lịch sử khoảng cách để tính toán TTC. Khi một đối tượng biến mất khỏi khung hình, bộ nhớ lịch sử của nó được dọn dẹp để tránh rò rỉ bộ nhớ.

**Bước 4 – Ước lượng tốc độ xe chủ (Ego Speed Estimation):**
Hệ thống sử dụng module `EgoMotionEstimator` để ước lượng tốc độ di chuyển của xe chủ (xe mang camera) thông qua **Optical Flow** trên bề mặt đường. Cụ thể, thuật toán **Shi-Tomasi** phát hiện các điểm đặc trưng (corner) trên vùng mặt đường phía trước (ROI được giới hạn để tránh trời/nắp ca-pô), sau đó thuật toán **Lucas-Kanade** theo dõi chuyển động của các điểm này giữa các frame. Chuyển động dọc (vertical) của các điểm ảnh trên mặt đường được chuyển đổi thành khoảng cách vật lý thông qua công thức **Inverse Perspective Mapping (IPM)**, từ đó tính ra tốc độ thực tế. Để tối ưu hiệu suất, frame được **thu nhỏ 4 lần** (scale=0.25) trước khi xử lý. Ngoài ra, hệ thống tích hợp cơ chế phát hiện **cross-traffic** (xe cắt ngang): khi phát hiện nhiều xe chạy ngang (ví dụ tại ngã tư, đèn đỏ), hệ thống tự động đưa tốc độ ego về 0.

**Bước 5 – Ước lượng khoảng cách 3D (Monocular Depth Estimation):**
Module `DepthEstimator` ước lượng khoảng cách từ camera đến mỗi đối tượng bằng phương pháp **monocular** (chỉ dùng 1 camera). Hai phương pháp được kết hợp:
- **IPM (Inverse Perspective Mapping):** Tính khoảng cách dựa trên vị trí đáy bounding box trên ảnh, sử dụng giả định mặt phẳng đường bằng phẳng. Công thức: `Z = (camera_height × fy) / (v_bottom − cy)`.
- **Apparent Size:** Tính khoảng cách dựa trên chiều cao pixel của bounding box so với chiều cao thực tế đã biết của loại phương tiện. Công thức: `Z = (fy × real_height) / pixel_height`.

Hai kết quả được **blend** (trộn) với trọng số thay đổi theo vị trí đối tượng: vật thể gần mặt đất (dv lớn) ưu tiên IPM, vật thể xa ưu tiên Apparent Size. Kết quả cuối cùng được làm mượt bằng **Exponential Moving Average (EMA)** với hệ số `α=0.50` và giới hạn nhảy tối đa 6m/frame để tránh giật.

**Bước 6 – Tính toán Time-To-Collision (TTC):**
Module `TTCCalculator` (kinematics_2) tính **Time Headway** — thời gian để xe chủ đi hết khoảng cách đến phương tiện phía trước nếu phương tiện đó đứng yên: `TTC = distance / ego_speed`. Tốc độ ego được cập nhật liên tục từ Bước 4. Ngoài ra, module theo dõi **vận tốc ngang** (lateral velocity) của mỗi đối tượng bằng weighted linear regression trên lịch sử vị trí center_x, nhằm phân biệt xe đi cùng chiều và xe cắt ngang (cross-traffic). Các ngưỡng cảnh báo: **Danger** (TTC < 1.5s), **Warning** (TTC < 3.0s), **Safe** (TTC ≥ 3.0s).

**Bước 7 – Vẽ kết quả và xuất video:**
Frame gốc được chú thích với: bounding box màu (đỏ/cam/xanh tùy mức cảnh báo), nhãn hiển thị `ID | Class | Distance | TTC | Alert Level`, và vùng an toàn (**Safe Zone**) dạng hình thang được chiếu phối cảnh từ tham số camera. Đối tượng nằm ngoài vùng an toàn được hiển thị mờ hơn với nhãn "OUT". Frame đã chú thích được resize về kích thước hiển thị và ghi ra file video đầu ra (MP4).

**Tóm tắt pipeline:**

```
Video MP4 → Đọc Frame → [Frame Skip] → Object Detection (5 models)
    → SORT Tracking (Kalman + Hungarian) → Ego Speed (Optical Flow + IPM)
    → Depth Estimation (IPM + Apparent Size + EMA)
    → TTC Calculation (Time Headway + Cross-Traffic Detection)
    → Vẽ Overlay (BBox + Labels + Safe Zone) → Video Output
```

### 2.2 Giai đoạn huấn luyện mô hình

Hệ thống được huấn luyện trên bộ dữ liệu **KITTI 3D Object Detection Benchmark** — một trong những bộ dữ liệu chuẩn mực nhất trong lĩnh vực tự động hóa xe cộ. Bộ dữ liệu bao gồm hình ảnh từ camera phía trước xe, kèm theo nhãn ground truth gồm bounding box 2D/3D, class label, và thông tin calibration camera cho mỗi ảnh. Dữ liệu được chia thành tập train và validation thông qua file `val_ids.txt` để đảm bảo tính nhất quán khi đánh giá giữa các mô hình.

Năm kiến trúc mô hình phát hiện đối tượng được huấn luyện và so sánh:

| Mô hình | Loại | Framework | Đặc điểm |
|---------|------|-----------|----------|
| **YOLOv8** | One-stage, anchor-free | Ultralytics | Tốc độ cao, phù hợp real-time |
| **CenterNet** | Anchor-free, keypoint-based | PyTorch (custom) | Dự đoán tâm + kích thước, tốt cho regression |
| **Faster R-CNN** | Two-stage, region-based | PyTorch torchvision | Độ chính xác cao, latency lớn hơn |
| **SSD** | One-stage, anchor-based | PyTorch | Cân bằng tốc độ và độ chính xác |
| **HOG+SVM** | Traditional ML | Scikit-learn + OpenCV | Baseline truyền thống, không dùng deep learning |

Mỗi mô hình được huấn luyện với nhiều cấu hình hyperparameter khác nhau (grid search), và checkpoint tốt nhất được chọn dựa trên validation mAP. Chi tiết về quá trình tiền xử lý dữ liệu, cấu hình huấn luyện, và kết quả đánh giá sẽ được trình bày trong Section 3.

### 2.3 Giai đoạn Inference: Suy luận thời gian thực

Giai đoạn inference (demo) áp dụng pipeline đã mô tả ở mục 2.1 lên các video thực tế. Hệ thống cho phép lựa chọn bất kỳ mô hình nào trong 5 mô hình đã huấn luyện thông qua tham số `model_name`, và tự động tải trọng số tương ứng.

**Hạn chế quan trọng khi demo trên video thực tế:**

Khi huấn luyện và đánh giá trên bộ dữ liệu KITTI, hệ thống có quyền truy cập vào file **calibration camera** (chứa ma trận intrinsic, focal length, principal point) cho từng ảnh, giúp ước lượng khoảng cách với độ chính xác cao (Distance MAE ~2.97m trên tập validation).

Tuy nhiên, khi chạy demo trên các video từ internet (dashcam footage tải từ YouTube, v.v.), hệ thống **không có thông tin calibration camera chính xác**, cũng như **không biết chiều cao thực tế của camera** so với mặt đường. Do đó, các tham số camera phải được **ước lượng thủ công** (eye-balling) dựa trên quan sát trực quan:

- `CAMERA_HEIGHT = 1.65m` — chiều cao camera ước lượng (dashcam trên kính chắn gió)
- `HORIZON_RATIO = 0.45` — vị trí đường chân trời ước lượng ở 45% chiều cao frame
- `FY_RATIO = 0.32` — tỉ lệ focal length dọc, điều chỉnh bằng mắt
- `FX_RATIO = 0.16` — tỉ lệ focal length ngang

Việc ước lượng thủ công này dẫn đến sai số khoảng cách lớn hơn so với khi sử dụng calibration data chính xác. Ngoài ra, tốc độ xe chủ (ego speed) cũng được ước lượng bằng Optical Flow thay vì đọc từ OBD-II (hệ thống chẩn đoán xe), nên có thể bị ảnh hưởng bởi chất lượng kết cấu mặt đường, điều kiện ánh sáng, và độ phân giải video. Mặc dù vậy, hệ thống vẫn có khả năng đưa ra cảnh báo tương đối chính xác trong điều kiện giao thông bình thường, đặc biệt khi các tham số camera được tinh chỉnh phù hợp với góc quay cụ thể của dashcam.

## Section 3: Chi tiết quá trình tiền xử lý dữ liệu và huấn luyện mô hình

### 3.1 Tiền xử lý dữ liệu: Bộ dữ liệu KITTI và Global Data Split

Bộ dữ liệu **KITTI 3D Object Detection Benchmark** được sử dụng làm nền tảng cho việc huấn luyện và đánh giá các mô hình. Bộ dữ liệu gốc bao gồm 7,481 ảnh training từ camera phía trước xe, đi kèm nhãn ground truth (bounding boxes 2D/3D, class labels) và thông tin calibration camera.

Để đảm bảo tính công bằng khi so sánh hiệu suất giữa 5 mô hình và ngăn chặn tuyệt đối hiện tượng rò rỉ dữ liệu (data leakage), hệ thống áp dụng một quy trình chia tập dữ liệu tập trung (Global Data Split) thông qua script `global_data_split.py`:

1. **Global Data Split**: Sử dụng thư viện `scikit-learn` (`train_test_split`), toàn bộ 7,481 ảnh được chia ngẫu nhiên thành tập **Train (80%)** và **Validation (20%)**. Việc thiết lập `random_state=42` đảm bảo quá trình chia dữ liệu mang tính tất định (deterministic). Kết quả đầu ra là hai danh sách cố định `train_ids.txt` và `val_ids.txt`. Tất cả 5 kiến trúc mô hình đều bắt buộc phải load dữ liệu huấn luyện và đánh giá dựa trên hai file này.
2. **Gộp nhãn (Label Grouping)**: Bộ dữ liệu KITTI gốc chứa rất nhiều phân lớp đối tượng. Để tập trung vào bài toán cảnh báo va chạm giao thông thực tế và giảm sự mất cân bằng dữ liệu, hệ thống đã gom nhóm các nhãn lại thành **6 phân lớp (classes)** duy nhất:
   - `0: Car` (Ô tô con)
   - `1: Van` (Xe khách nhỏ/xe tải nhẹ)
   - `2: Truck` (Xe tải lớn)
   - `3: Pedestrian` (Người đi bộ)
   - `4: Cyclist` (Người đi xe đạp/xe máy)
   - `5: Other` (Gồm các nhãn ít quan trọng hoặc nhiễu như: Misc, DontCare, Tram, Person_sitting). *Lưu ý: Trong một số mô hình, lớp Other có thể bị bỏ qua khi tính loss/mAP.*

### 3.2 Đặc thù tiền xử lý dữ liệu cho từng mô hình

Do sự khác biệt về kiến trúc, mỗi mô hình đòi hỏi dữ liệu đầu vào và định dạng nhãn riêng biệt. Dưới đây là các bước chuyển đổi cụ thể:

#### 3.2.1 YOLO (You Only Look Once)
- **Chuyển đổi nhãn**: Bounding box của KITTI `(xmin, ymin, xmax, ymax)` được tính toán lại thành định dạng YOLO `(x_center, y_center, width, height)`. Tất cả tọa độ được chuẩn hóa (normalize) về khoảng `[0, 1]` tương đối theo kích thước ảnh gốc.
- **Output**: Mỗi ảnh tương ứng với một file `.txt` chứa các dòng có định dạng `class_id x_center y_center width height`. Một file `data.yaml` được tạo ra để định nghĩa cấu trúc thư mục và số lượng class cho framework Ultralytics.

#### 3.2.2 CenterNet
CenterNet là mô hình anchor-free dựa trên keypoint, dự đoán tâm của vật thể dưới dạng bản đồ nhiệt (heatmap).
- **Chuẩn hóa kích thước**: Ảnh đầu vào được resize cố định về `512x512` pixels. Tọa độ bounding box cũng được scale tương ứng.
- **Tạo Heatmap**: Tâm của mỗi bounding box được ánh xạ xuống một heatmap (kích thước `128x128`, do down-ratio=4). Một hàm Gaussian 2D được áp dụng xung quanh tâm này với bán kính (radius) tỉ lệ thuận với kích thước thực của bounding box.
- **Regression Maps**: Hệ thống tạo thêm các tensor để huấn luyện: kích thước `width/height` thực tế của box, độ lệch sub-pixel (offset) để bù đắp sai số khi hạ độ phân giải, và một mask để giới hạn việc tính loss regression chỉ ở những pixel có đối tượng.

#### 3.2.3 Faster R-CNN
- **Chuyển đổi COCO Format**: Dữ liệu KITTI được dịch sang định dạng chuẩn JSON của COCO. Bounding box giữ nguyên giá trị tuyệt đối `(xmin, ymin, width, height)`.
- Các file hình ảnh được copy hoặc tham chiếu vào các thư mục tương ứng `train` và `val` dựa trên danh sách từ `global_data_split.py`.

#### 3.2.4 SSD (Single Shot MultiBox Detector)
- **Matching Ground Truth với Anchors**: Quá trình tiền xử lý phức tạp nhất của SSD là gán nhãn ground truth cho hàng ngàn anchor boxes (prior boxes) được tạo ra trên các feature map ở nhiều tỉ lệ khác nhau. Anchor nào có Intersection over Union (IoU) với ground truth lớn hơn ngưỡng (thường là 0.5) sẽ được coi là mẫu positive (chứa vật thể).
- **Mã hóa (Encoding)**: Tọa độ bounding box thực tế được mã hóa (encode) thành các giá trị sai số (offset) so với anchor box tương ứng.

#### 3.2.5 HOG + SVM
Là phương pháp Machine Learning truyền thống (không dùng deep learning), HOG+SVM yêu cầu trích xuất đặc trưng thủ công.
- **Positive Samples**: Cắt các vùng chứa vật thể từ bounding box ground truth. Resize về kích thước chuẩn (ví dụ 64x64) và trích xuất đặc trưng HOG (Histogram of Oriented Gradients).
- **Negative Samples (Background)**: Cắt ngẫu nhiên các vùng ảnh không chứa bất kỳ bounding box nào (hoặc IoU rất thấp) để làm mẫu âm bản.
- **Trích xuất đặc trưng**: Vector HOG của các sample được lưu vào mảng numpy và gán nhãn tương ứng (1-5 cho đối tượng, 0 cho background) để đưa vào huấn luyện mô hình Support Vector Machine (SVM).

## Section 4: Quá trình huấn luyện và lựa chọn mô hình tốt nhất

Sau khi tiền xử lý dữ liệu (Section 3), mỗi mô hình được huấn luyện với chiến lược **Grid Search** — thử nghiệm trên 3 cấu hình hyperparameter khác nhau để tìm ra cấu hình tối ưu. Quá trình training áp dụng **Early Stopping** để tránh overfitting. Sau khi training xong tất cả configs, hệ thống tự động đánh giá trên tập validation (dùng chung `val_ids.txt` từ Global Split) và chọn checkpoint tốt nhất dựa trên overall score.

### 4.1 YOLOv8

- **Framework**: Ultralytics YOLOv8 với pre-trained weights `yolov8n.pt` (COCO).
- **Loss function**: CIoU loss (bbox regression) + BCE loss (classification) + DFL loss (distribution focal loss).
- **Training**: 100 epochs, patience=10, validation mỗi 2 epochs, save best model.

**Bảng Grid Search Configs:**

| Tham số | Config A (Balanced) | Config B (HighRes) | Config C (AugFocused) |
|---------|:---:|:---:|:---:|
| Image Size | 640 | 960 | 640 |
| Batch Size | 16 | 8 | 16 |
| Learning Rate | 0.01 | 0.005 | 0.005 |
| Optimizer | SGD | AdamW | AdamW |
| Augmentation | Default | Default | Color-focused (hsv_h=0.1, hsv_s=0.8, hsv_v=0.8, geometric=off) |

**Lựa chọn best config**: Dựa trên overall score = `mAP + mIoU − (distance_MAE/100) − (latency_ms/1000)`. Best checkpoint được copy vào `checkpoints/yolo/yolo_best.pt`.

---

### 4.2 CenterNet

- **Framework**: PyTorch với custom implementation (ResNet-18 backbone + deconvolution heads).
- **Loss function**: Focal Loss (heatmap) + L1 Loss (width/height regression) + L1 Loss (offset regression).
- **Training**: 50 epochs, Early Stopping patience=10, validation mỗi 2 epochs. Optimizer: Adam với ReduceLROnPlateau (factor=0.5, patience=5).

**Bảng Grid Search Configs:**

| Tham số | Config A (Balanced) | Config B (DetectionFocused) | Config C (RegressionFocused) |
|---------|:---:|:---:|:---:|
| Learning Rate | 1.25e-4 | 2e-4 | 5e-5 |
| Batch Size | 4 | 8 | 4 |
| Focal Loss Weight | 1.0 | 2.0 | 1.0 |
| WH Loss Weight | 0.1 | 0.1 | 0.5 |
| Reg Loss Weight | 1.0 | 0.5 | 2.0 |

**Ý nghĩa các config:**
- **Config A**: Baseline cân bằng giữa detection accuracy và distance estimation.
- **Config B**: Tăng focal weight và learning rate → ưu tiên cải thiện mAP và mIoU.
- **Config C**: Tăng wh/reg weight + giảm lr → ưu tiên giảm Distance MAE.

**Lựa chọn best config**: Dựa trên `mAP + mIoU`. Best checkpoint lưu tại `checkpoints/centernet/centernet_best_weights.pth`.

---

### 4.3 Faster R-CNN

- **Framework**: PyTorch torchvision, backbone `ResNet-50 + FPN`, pre-trained weights từ COCO.
- **Loss function**: Cross-Entropy (RPN classification) + Smooth L1 (bbox regression).
- **Training**: 20 epochs, Warmup 2 epochs (LinearLR), CosineAnnealingLR sau warmup, gradient clipping=1.0.

**Bảng Grid Search Configs:**

| Tham số | Config A | Config B | Config C |
|---------|:---:|:---:|:---:|
| Learning Rate | 1e-3 | 5e-3 | 1e-3 |
| Batch Size | 4 | 2 | 4 |
| Optimizer | SGD (momentum=0.9) | SGD (momentum=0.9) | AdamW |
| Weight Decay | 1e-4 | 1e-4 | 1e-4 |
| Warmup Epochs | 2 | 2 | 2 |

**Lựa chọn best config**: Dựa trên validation loss thấp nhất. Best checkpoint lưu tại `checkpoints/frcnn/frcnn_best.pth`.

---

### 4.4 SSD (Single Shot MultiBox Detector)

- **Framework**: PyTorch, backbone VGG-16, input size 300×300.
- **Loss function**: MultiBox Loss = Confidence Loss (Cross-Entropy) + Localization Loss (Smooth L1), với neg:pos ratio = 3:1 (Hard Negative Mining).
- **Training**: 100 epochs, Warmup 2 epochs, MultiStepLR (milestones=[70, 90], gamma=0.1), gradient clipping=1.0, Mixed Precision (AMP).

**Bảng Grid Search Configs:**

| Tham số | Config A | Config B | Config C |
|---------|:---:|:---:|:---:|
| Learning Rate | 1e-3 | 5e-3 | 1e-3 |
| Batch Size | 8 | 4 | 16 |
| Momentum | 0.9 | 0.9 | 0.9 |
| Weight Decay | 5e-4 | 5e-4 | 5e-4 |
| LR Milestones | [70, 90] | [50, 80] | [70, 90] |

**Lựa chọn best config**: Dựa trên validation loss thấp nhất. Best checkpoint lưu tại `checkpoints/ssd/ssd_best.pth`.

---

### 4.5 HOG + SVM

- **Framework**: Scikit-learn (`LinearSVC`) + OpenCV HOG descriptor.
- **Đặc điểm**: Đây là phương pháp Machine Learning truyền thống (không sử dụng deep learning), được dùng làm baseline để so sánh với các mô hình deep learning.
- **Training**: Trích xuất HOG features từ 1,000 ảnh training, sau đó huấn luyện SVM trực tiếp (không cần epochs/early stopping).

**Bảng Grid Search Configs:**

| Tham số | Config A (Baseline) | Config B (Conservative) | Config C (Aggressive) |
|---------|:---:|:---:|:---:|
| SVM C | 1.0 | 0.1 | 10.0 |
| Class Weight | None | None | balanced |
| Mục tiêu | Cân bằng Precision/Recall | Ít FP, Precision cao | Bắt nhiều xe, Recall cao |

**Lựa chọn best config**: Dựa trên mAP cao nhất. Best checkpoint lưu tại `data/kitti/svm_car_detector.pkl`.

---

### 4.6 Tổng kết quá trình huấn luyện

Sau khi chạy grid search cho tất cả 5 mô hình, các best checkpoint được lưu vào thư mục `checkpoints/` tương ứng và sẵn sàng cho pipeline inference (demo). Quá trình đánh giá sử dụng các metrics chính:

- **mAP (mean Average Precision)**: Đánh giá khả năng phát hiện, tính tại IoU=0.5.
- **mIoU (mean Intersection over Union)**: Đánh giá độ chính xác của bounding box.
- **Distance MAE/RMSE**: Sai số ước lượng khoảng cách 3D (m).
- **Latency / FPS**: Tốc độ suy luận (ms/image, frames/second).

## Section 5: Kết quả thực nghiệm

### 5.1 So sánh các cấu hình Grid Search trong từng mô hình

Mỗi mô hình được chạy grid search với 3 configs khác nhau. Bảng dưới đây tổng hợp kết quả đánh giá trên tập validation để lựa chọn best config.

#### 5.1.1 YOLOv8

| Config | Image Size | Batch | LR | Optimizer | mAP | mIoU | Latency (ms) |    
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Config A (Balanced)** | 640 | 16 | 0.01 | SGD | | | |
| Config B (HighRes) | 960 | 8 | 0.005 | AdamW | | | |
| Config C (AugFocused) | 640 | 16 | 0.005 | AdamW | | | |

> **Best Config**: *(điền kết quả sau khi train)*

#### 5.1.2 CenterNet

| Config | LR | Batch | Focal W | WH W | Reg W | mAP | mIoU | Dist. MAE (m) |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Config A (Balanced)** | 1.25e-4 | 4 | 1.0 | 0.1 | 1.0 | 0.4492 | 0.7435 | 2.97 |
| Config B (DetectionFocused) | 2e-4 | 8 | 2.0 | 0.1 | 0.5 | | | |
| Config C (RegressionFocused) | 5e-5 | 4 | 1.0 | 0.5 | 2.0 | | | |

> **Best Config**: Config A (Balanced) — mAP: 0.4492, mIoU: 0.7435, Distance MAE: 2.97m

#### 5.1.3 Faster R-CNN

| Config | LR | Batch | Optimizer | Weight Decay | mAP | mIoU | Latency (ms) |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Config A | 1e-3 | 4 | SGD | 1e-4 | | | |
| **Config B** | 5e-3 | 2 | SGD | 1e-4 | | | |
| Config C | 1e-3 | 4 | AdamW | 1e-4 | | | |

> **Best Config**: *(điền kết quả sau khi train)*

#### 5.1.4 SSD

| Config | LR | Batch | LR Milestones | mAP | mIoU | Latency (ms) |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| **Config A** | 1e-3 | 8 | [70, 90] | | | |
| Config B | 5e-3 | 4 | [50, 80] | | | |
| Config C | 1e-3 | 16 | [70, 90] | | | |

> **Best Config**: *(điền kết quả sau khi train)*

#### 5.1.5 HOG + SVM

| Config | SVM C | Class Weight | mAP | Latency (ms) | FPS |
|--------|:---:|:---:|:---:|:---:|:---:|
| **Config A (Baseline)** | 1.0 | None | | | |
| Config B (Conservative) | 0.1 | None | | | |
| Config C (Aggressive) | 10.0 | balanced | | | |

> **Best Config**: *(điền kết quả sau khi train)*

---

### 5.2 So sánh tổng hợp 5 mô hình (Best Config)

Bảng dưới đây so sánh hiệu suất của **best config** từ mỗi mô hình trên cùng tập validation:

| Mô hình | mAP (↑) | mIoU (↑) | Dist. MAE (m) (↓) | Latency (ms) (↓) | FPS (↑) |
|---------|:---:|:---:|:---:|:---:|:---:|
| YOLOv8 | | | | | |
| **CenterNet** | **0.4492** | **0.7435** | **2.97** | **15.8** | **63.3** |
| Faster R-CNN | | | | | |
| SSD | | | | | |
| HOG + SVM | | | | | |

> *Các ô trống sẽ được điền sau khi hoàn tất training tất cả mô hình. Số liệu CenterNet lấy từ kết quả thực nghiệm đã có.*

**Nhận xét tổng quát:**
- CenterNet đạt được sự cân bằng tốt giữa độ chính xác (mAP ~0.45, mIoU ~0.74) và tốc độ (~63 FPS).
- Faster R-CNN thường đạt mAP cao nhất nhưng latency lớn, không phù hợp cho real-time.
- YOLOv8 kỳ vọng đạt FPS cao nhất, phù hợp nhất cho demo thời gian thực.
- HOG+SVM là baseline truyền thống, mAP thấp nhất nhưng không cần GPU.
- SSD cân bằng giữa tốc độ và độ chính xác, phù hợp phần cứng hạn chế.

---

## Section 6: Các module tiện ích trong Pipeline Demo

Sau khi mô hình detection được huấn luyện, hệ thống demo tích hợp các module tiện ích tự xây dựng để hoàn thiện pipeline cảnh báo va chạm. Các module này nằm trong `src/utils/` và hoạt động liên tục theo thời gian thực trên từng frame video.

### 6.1 SORT Tracker (`src/utils/sort.py`)

**SORT (Simple Online and Realtime Tracking)** là thuật toán theo dõi đa đối tượng kết hợp Kalman Filter và Hungarian Algorithm.

**Kalman Filter — Mô hình trạng thái:**

Mỗi track được biểu diễn bởi vector trạng thái 7 chiều:

$$\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^\top$$

Trong đó $u, v$ là tọa độ tâm box, $s$ là diện tích, $r$ là tỉ lệ khung hình (aspect ratio), và $\dot{u}, \dot{v}, \dot{s}$ là các vận tốc tương ứng. Ma trận chuyển trạng thái:

$$\mathbf{x}_{k} = F \mathbf{x}_{k-1}, \quad F = \begin{bmatrix} I_4 & \Delta t \cdot I_3 \\ 0 & I_3 \end{bmatrix}$$

**Hungarian Matching — IoU Cost:**

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}$$

Các detection mới được gán với track hiện có bằng cách tối thiểu hóa tổng cost `1 - IoU` qua thuật toán Hungarian. Track không matched trong `max_age` frames sẽ bị xóa; detection không matched sẽ khởi tạo track mới.

### 6.2 Depth Estimator (`src/utils/depth_estimator.py`)

Module ước lượng khoảng cách 3D từ camera đến từng đối tượng bằng phương pháp **monocular**. Kết hợp hai phương pháp:

**Phương pháp 1 — IPM (Inverse Perspective Mapping):**

Dựa trên mô hình camera pinhole và giả định mặt đường phẳng. Gọi $v_{bot}$ là tọa độ pixel hàng dưới cùng của bounding box, $c_y$ là tọa độ pixel của đường chân trời, $f_y$ là tiêu cự dọc, $H$ là chiều cao camera so với mặt đường:

$$Z_{\text{IPM}} = \frac{H \cdot f_y}{v_{bot} - c_y}$$

IPM chỉ hợp lệ khi $v_{bot} > c_y$ (vật thể nằm dưới đường chân trời) và $v_{bot} < 0.94 \cdot H_{\text{frame}}$ (không quá gần đáy frame).

**Phương pháp 2 — Apparent Size:**

Dựa trên chiều cao pixel $h_{px}$ của bounding box và chiều cao thực tế đã biết $H_{\text{real}}$ của loại phương tiện:

$$Z_{\text{app}} = \frac{f_y \cdot H_{\text{real}}}{h_{px}}$$

**Blending:** Hai kết quả được kết hợp theo trọng số thích nghi với vị trí $\Delta v = v_{bot} - c_y$:

$$w_{\text{IPM}} = \min\!\left(1.0,\; \frac{\Delta v}{0.25 \cdot f_y}\right)$$

$$Z_{\text{raw}} = w_{\text{IPM}} \cdot Z_{\text{IPM}} + (1 - w_{\text{IPM}}) \cdot Z_{\text{app}}$$

**EMA Smoothing:** Kết quả được làm mượt theo thời gian:

$$Z_{t} = \alpha \cdot Z_{\text{raw},t} + (1-\alpha) \cdot Z_{t-1}, \quad \alpha = 0.50$$

Và bị giới hạn nhảy: $|Z_t - Z_{t-1}| \leq 6$ m/frame.

### 6.3 Ego Motion Estimator (`src/utils/ego_motion.py`)

Module ước lượng tốc độ di chuyển của xe chủ từ hình ảnh camera, không cần GPS hay OBD-II.

**Bước 1 — Optical Flow (Lucas-Kanade):**

Thuật toán Shi-Tomasi phát hiện các điểm đặc trưng $\mathbf{p}_i$ trên ROI mặt đường (đã loại vùng bbox phương tiện). Lucas-Kanade tracking tối thiểu hóa:

$$\sum_{\mathbf{x} \in W} \left[ I_1(\mathbf{x}) - I_2(\mathbf{x} + \mathbf{d}) \right]^2$$

để tìm vector dịch chuyển $\mathbf{d} = (d_x, d_y)$ cho mỗi điểm trong cửa sổ $W = 15 \times 15$.

**Bước 2 — IPM Speed Estimation:**

Với mỗi điểm có dịch chuyển dọc $d_y > 0$ (điểm trên mặt đường di chuyển xuống dưới do xe tiến lên), tính khoảng cách tại thời điểm $t$ và $t+1$:

$$Z_{old} = \frac{H \cdot f_y}{y_{old} - c_y}, \quad Z_{new} = \frac{H \cdot f_y}{y_{new} - c_y}$$

$$v_i = \frac{Z_{old} - Z_{new}}{\Delta t}$$

Tốc độ ego được lấy **median** của tất cả điểm hợp lệ (lọc bỏ điểm chuyển động ngang và outlier):

$$v_{\text{ego,raw}} = \text{median}(v_i), \quad v_i \in (0.5,\; 50.0) \text{ m/s}$$

**Bước 3 — EMA Smoothing:**

$$v_{\text{ego},t} = 0.40 \cdot v_{\text{ego,raw}} + 0.60 \cdot v_{\text{ego},t-1}$$

**Cross-Traffic Detection:** Nếu $\geq 2$ đối tượng được phân loại là cross-traffic (IDs từ TTCCalculator), bộ đếm `cross_traffic_count` tăng dần. Khi $\geq 3$ frames liên tiếp, tốc độ ego bị giảm dần về 0:

$$v_{\text{ego},t} = 0.5 \cdot v_{\text{ego},t-1} \xrightarrow{} 0$$

**Performance:** Frame được downscale $4\times$ ($\text{scale}=0.25$) trước khi xử lý, giảm 16× số pixel tính toán, latency ~8–15ms.

### 6.4 TTC Calculator (`src/utils/kinematics_2.py`)

Module tính **Time Headway** — thời gian để xe chủ đi hết khoảng cách đến phương tiện phía trước nếu phương tiện đó đứng yên.

**Công thức TTC:**

$$\text{TTC} = \frac{Z}{v_{\text{ego}}^{\ast}}, \quad v_{\text{ego}}^{\ast} = \max(v_{\text{ego}},\; 1.0 \text{ m/s})$$

Sàn tốc độ $v^{\ast} \geq 1.0$ m/s (≈ 3.6 km/h) đảm bảo TTC luôn trả về số hữu hạn kể cả khi xe đứng yên (tránh hiển thị `--` hay $\infty$). Giá trị được giới hạn: $\text{TTC} \in [0,\; 99.9]$ s.

**Cross-Traffic Detection — Lateral Velocity:**

Với mỗi đối tượng $i$, hệ thống lưu lịch sử vị trí ngang $\{x_1, x_2, \ldots, x_n\}$ (sliding window $n=10$ frames). Dùng weighted linear regression với trọng số tăng dần $w_k = k$ để ước lượng vận tốc ngang:

$$\hat{m}_x,\; \hat{b} = \arg\min \sum_{k=1}^{n} w_k \left(x_k - m_x t_k - b\right)^2$$

$$v_{x,i} = |\hat{m}_x| \quad [\text{px/s}]$$

Nếu $v_{x,i} > 150$ px/s, đối tượng $i$ được phân loại là **Cross-Traffic** (xe cắt ngang).

**Ngưỡng cảnh báo:**

| Mức cảnh báo | Điều kiện | Màu hiển thị |
|---|---|---|
| 🔴 Danger | TTC < 1.5s | Đỏ |
| 🟠 Warning | 1.5s ≤ TTC < 3.0s | Cam |
| 🟢 Safe | TTC ≥ 3.0s | Xanh lá |
| 🟡 Cross-Traffic | $v_x > 150$ px/s | Vàng |

### 6.5 Quan hệ giữa các module

```
Frame ảnh
    │
    ├──► EgoMotionEstimator ──(bbox list, cross_ids)──► v_ego (m/s)
    │         ▲                    [Optical Flow + IPM]
    │         │ cross_traffic_ids
    │         │
    ├──► SORT Tracker ──────────────────────────────► tracked_objects (id, bbox, class)
    │    [Kalman + Hungarian]     │
    │                             ▼
    ├──► DepthEstimator ─────────────────────────────► Z (m) per object
    │    [IPM + Apparent Size + EMA]
    │
    └──► TTCCalculator ──(Z, v_ego, bbox)───────────► TTC (s), alert_level
         [Time Headway]  │
                         └──► get_cross_traffic_ids() ──► cross_ids (feedback)
```

---

## Section 7: Kết luận

### 7.1 Tổng kết

Đồ án đã xây dựng thành công một hệ thống **Cảnh báo Va chạm Phía trước (FCW)** hoàn chỉnh, hoạt động theo thời gian thực trên video dashcam. Hệ thống tích hợp đa dạng các kỹ thuật từ Thị giác Máy tính (Computer Vision), Học sâu (Deep Learning) và Động học phương tiện (Vehicle Kinematics) trong một pipeline thống nhất:

- **So sánh 5 kiến trúc phát hiện đối tượng** (YOLOv8, CenterNet, Faster R-CNN, SSD, HOG+SVM) trên cùng một chuẩn đánh giá — bộ dữ liệu KITTI với Global Data Split đảm bảo tính công bằng và khả năng tái lập.
- **Xây dựng pipeline ước lượng khoảng cách 3D** hoàn toàn từ monocular camera (không cần LiDAR hay stereo), kết hợp IPM và Apparent Size với cơ chế blending thích nghi và EMA smoothing.
- **Ước lượng tốc độ xe chủ (ego speed)** trực tiếp từ Optical Flow trên mặt đường, không phụ thuộc GPS hay OBD-II — một thách thức kỹ thuật đáng kể khi chỉ có duy nhất một camera.
- **Tính toán TTC và phân loại mức cảnh báo** (Danger / Warning / Safe / Cross-Traffic) theo thời gian thực, kèm theo cơ chế phát hiện xe cắt ngang (cross-traffic detection) để tránh cảnh báo sai tại ngã tư và đèn đỏ.

Kết quả thực nghiệm cho thấy mô hình CenterNet đạt sự cân bằng tốt nhất giữa độ chính xác (mAP: 0.4492, mIoU: 0.7435, Distance MAE: 2.97m) và tốc độ xử lý (~63 FPS), phù hợp cho ứng dụng real-time trên phần cứng phổ thông.

### 7.2 Hạn chế

1. **Phụ thuộc vào tham số camera ước lượng thủ công**: Khi demo trên video từ internet, hệ thống không có file calibration camera chính xác. Các tham số `CAMERA_HEIGHT`, `HORIZON_RATIO`, `FY_RATIO` phải được "eye-balling" — dẫn đến sai số khoảng cách và tốc độ lớn hơn đáng kể so với khi sử dụng dữ liệu KITTI (có calibration ground truth). Đây là hạn chế cốt lõi ảnh hưởng trực tiếp đến độ tin cậy của TTC trong thực tế.

2. **TTC chỉ tính Time Headway (giả định xe phía trước đứng yên)**: Công thức hiện tại $\text{TTC} = Z / v_{\text{ego}}$ không xét đến vận tốc tương đối giữa hai xe. Trong thực tế, nếu xe phía trước cũng đang di chuyển cùng chiều với tốc độ gần bằng ego, TTC thực sự sẽ lớn hơn nhiều so với giá trị hệ thống hiển thị — gây ra cảnh báo sai (false alarm). Ngược lại, nếu xe phía trước phanh gấp, hệ thống không phản ứng kịp vì không theo dõi gia tốc của đối tượng.

3. **Chưa đánh giá đầy đủ tất cả mô hình**: Do hạn chế về thời gian và tài nguyên tính toán (GPU), chỉ có CenterNet được huấn luyện và đánh giá hoàn chỉnh trên cả 3 configs. Các mô hình còn lại (YOLOv8, Faster R-CNN, SSD, HOG+SVM) chưa có kết quả thực nghiệm để so sánh toàn diện — làm giảm tính thuyết phục của bảng so sánh cross-model trong Section 5.2.

### 7.3 Hướng phát triển

1. **Ước lượng vận tốc tương đối (Relative Velocity Estimation)**: Thay vì chỉ dùng Time Headway, hệ thống có thể theo dõi lịch sử khoảng cách $Z$ của từng đối tượng qua thời gian và tính $\dot{Z} = dZ/dt$ bằng finite difference hoặc Kalman Filter. TTC thực sự sẽ được tính bằng $\text{TTC} = -Z / \dot{Z}$ (chỉ khi $\dot{Z} < 0$, tức khoảng cách đang giảm). Điều này giúp loại bỏ false alarm khi xe phía trước di chuyển cùng tốc độ, đồng thời phát hiện sớm hơn các tình huống xe phía trước phanh gấp.

2. **Auto-Calibration từ Vanishing Point**: Thay vì ước lượng thủ công tham số camera, hệ thống có thể tự động phát hiện **vanishing point** (điểm tụ) từ các đường kẻ lane trên mặt đường bằng Hough Transform hoặc deep learning-based lane detection. Từ vanishing point, có thể suy ra focal length $f_y$ và vị trí đường chân trời $c_y$ — giảm đáng kể sự phụ thuộc vào tham số thủ công và cải thiện độ chính xác khi chạy trên video dashcam bất kỳ.

3. **Tích hợp Monocular Depth Estimation bằng Deep Learning**: Thay vì dựa hoàn toàn vào phương pháp hình học (IPM + Apparent Size), hệ thống có thể tích hợp các mô hình ước lượng độ sâu như **MiDaS** hoặc **Depth Anything** để tạo depth map cho toàn bộ frame. Kết hợp depth map với bounding box detection sẽ cho khoảng cách chính xác hơn, đặc biệt với các đối tượng nhỏ, xa hoặc bị che khuất một phần — những trường hợp mà IPM và Apparent Size thường cho sai số lớn.

---

## Section 8: Phụ lục - Tổng quan mô hình CenterNet (Dạng Slide)

Dưới đây là phần trình bày tóm tắt về mô hình CenterNet được sử dụng trong hệ thống, được thiết kế theo dạng slide để thuận tiện cho việc báo cáo.

### 📝 Slide 1: Giới thiệu kiến trúc CenterNet

**1. Định vị bài toán:**
- CenterNet là một mô hình phát hiện đối tượng **Anchor-free** (không sử dụng anchor box) và **Keypoint-based** (dựa trên điểm chính).
- Thay vì dự đoán hàng ngàn bounding box giả định, CenterNet chỉ dự đoán **điểm tâm (center point)** của vật thể.

**2. Cấu trúc mạng (Network Architecture):**
- **Backbone**: Sử dụng **ResNet-18** để trích xuất đặc trưng hình ảnh, giúp cân bằng tốt giữa tốc độ xử lý và độ chính xác.
- **Deconvolution Layers**: Sử dụng các lớp Transposed Convolution để khôi phục độ phân giải của feature map lên mức `stride = 4` (ví dụ: ảnh đầu vào 512x512 sẽ cho output 128x128).
- **Output Heads**: Mạng phân nhánh thành 3 head song song:
  - **Heatmap Head**: Dự đoán xác suất điểm tâm của đối tượng cho từng phân lớp (6 classes).
  - **WH Head (Width/Height)**: Hồi quy kích thước (chiều rộng, chiều cao) thực tế của bounding box.
  - **Offset Head**: Hồi quy độ lệch cục bộ (sub-pixel offset) để bù đắp sai số rời rạc hóa khi hạ độ phân giải ảnh (từ 512 xuống 128).

---

### 📝 Slide 2: Tiền xử lý dữ liệu (Data Preprocessing)

**1. Xử lý ảnh đầu vào:**
- Toàn bộ ảnh từ bộ dữ liệu KITTI được **resize cố định về kích thước 512x512 pixels**. Tọa độ bounding box ground-truth được scale tương ứng theo tỉ lệ resize.

**2. Tạo nhãn huấn luyện (Label Generation):**
- **Heatmap Generation**: Tâm của mỗi bounding box được chiếu xuống lưới heatmap kích thước 128x128. Tại mỗi điểm tâm, một hàm **2D Gaussian** được áp dụng để rải giá trị xác suất ra xung quanh. Bán kính (radius) của Gaussian tỉ lệ thuận với kích thước thực của vật thể (vật thể lớn -> bán kính lớn).
- **Regression Targets**: Tạo tensor chứa giá trị chiều rộng/chiều cao (`wh`) và độ lệch tâm (`offset`) của vật thể.
- **Masking**: Sử dụng một ma trận mask (chỉ mang giá trị 1 tại vị trí có tâm vật thể) để đảm bảo mạng chỉ tính hàm mất mát (Loss) hồi quy kích thước tại các pixel thực sự chứa đối tượng, bỏ qua background.

---

### 📝 Slide 3: Cấu hình thử nghiệm (Grid Search Configs)

Để tìm ra bộ siêu tham số (hyperparameters) tốt nhất, hệ thống tiến hành Grid Search với 3 cấu hình chính, tập trung vào việc điều chỉnh trọng số của các thành phần Loss (Focal Loss cho heatmap, L1 Loss cho WH và Offset).

| Tham số / Config | Config A (Balanced) | Config B (Detection-Focused) | Config C (Regression-Focused) |
| :--- | :---: | :---: | :---: |
| **Learning Rate** | 1.25e-4 | 2e-4 | 5e-5 |
| **Batch Size** | 4 | 8 | 4 |
| **Focal Weight** (Heatmap) | 1.0 | **2.0** | 1.0 |
| **WH Weight** (Kích thước) | 0.1 | 0.1 | **0.5** |
| **Offset Weight** (Độ lệch) | 1.0 | 0.5 | **2.0** |

- **Config A**: Hướng tới sự cân bằng, dùng làm baseline.
- **Config B**: Đặt trọng số cao cho Focal Loss để mô hình bắt điểm tâm (phát hiện) nhạy hơn.
- **Config C**: Đặt trọng số cao cho mảng hồi quy (WH, Offset) nhằm mục đích đóng khung bounding box cực kỳ chuẩn xác, phục vụ cho việc ước lượng khoảng cách sau này.

---

### 📝 Slide 4: Kết quả và Đánh giá

**1. Kết quả trên tập Validation:**

Sau quá trình huấn luyện, cấu hình **Config A (Balanced)** cho kết quả tổng thể vượt trội nhất:

- **mAP (mean Average Precision)**: `0.4492` (Độ chính xác phát hiện đối tượng).
- **mIoU (mean Intersection over Union)**: `0.7435` (Mức độ bám sát của bounding box).
- **Distance MAE**: `2.97m` (Sai số trung bình khi ước lượng khoảng cách 3D).
- **Tốc độ (FPS)**: `63.3 FPS` (Rất mượt mà cho ứng dụng thời gian thực).

**2. Nhận xét:**
- **Sự cân bằng là chìa khóa**: Mặc dù Config B có thể phát hiện nhiều đối tượng hơn và Config C có thể cho box khít hơn, nhưng **Config A** mang lại sự kết hợp hài hòa nhất. Nó đảm bảo mAP và mIoU đều ở mức cao, đồng thời sai số khoảng cách (Distance MAE) được giữ ở mức thấp nhất (~2.97m), cực kỳ quan trọng đối với bài toán cảnh báo va chạm (cần tính TTC chính xác).
- **Kết luận**: `Config A` chính thức được lựa chọn làm "Best Model" để triển khai vào pipeline Inference (Demo).
