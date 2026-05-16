"""
Global Data Splitter cho hệ thống CWS.
Đọc toàn bộ ảnh từ KITTI và chia thành tập Train/Val cố định (Global Split).
Tất cả các model (YOLO, SSD, FRCNN, CenterNet, HOG) ĐỀU PHẢI dùng chung danh sách này
để đảm bảo tính công bằng và chống Data Leakage tuyệt đối.
"""

import os
from pathlib import Path
from sklearn.model_selection import train_test_split

def main():
    print("="*60)
    print("🌍 KHỞI TẠO GLOBAL DATA SPLIT CHO CWS")
    print("="*60)

    # 1. Xác định đường dẫn gốc
    # Tự động lấy thư mục chứa file này làm gốc (Project Root)
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    
    data_dir = PROJECT_ROOT / "data" / "kitti" / "training" / "image_2"
    output_dir = PROJECT_ROOT / "data" / "kitti" / "global_splits"

    if not data_dir.exists():
        print(f"[LỖI] Không tìm thấy thư mục ảnh: {data_dir}")
        print("Vui lòng đảm bảo bạn đang chạy file này ở thư mục gốc của project!")
        return

    # Tạo thư mục output nếu chưa có
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Quét toàn bộ file ảnh
    print(f"[*] Đang quét ảnh KITTI tại: {data_dir.relative_to(PROJECT_ROOT)}")
    all_images = sorted(list(data_dir.glob("*.png")))
    
    # Chỉ lấy phần tên file không có đuôi .png (Ví dụ: "000000", "000001")
    image_ids = [img.stem for img in all_images]

    total_images = len(image_ids)
    if total_images == 0:
        print("[LỖI] Không tìm thấy file .png nào trong thư mục!")
        return

    print(f"[*] Tìm thấy tổng cộng {total_images} ảnh.")

    # 3. Chia tập Train / Val (Sử dụng cấu hình hệt như cũ của YOLO: Tỉ lệ 80/20, Seed=42)
    # Việc chốt cứng random_state=42 đảm bảo dù anh chạy script này 100 lần 
    # thì nó vẫn ra đúng 1 danh sách duy nhất.
    print("[*] Đang chia tập Train/Val (Tỉ lệ 80/20, Seed=42)...")
    train_ids, val_ids = train_test_split(image_ids, test_size=0.2, random_state=42)

    # 4. Ghi ra file text
    train_file = output_dir / "train_ids.txt"
    val_file = output_dir / "val_ids.txt"

    with open(train_file, "w", encoding="utf-8") as f:
        f.write("\n".join(train_ids))

    with open(val_file, "w", encoding="utf-8") as f:
        f.write("\n".join(val_ids))

    print("\n[THÀNH CÔNG] Đã tạo xong Global Split!")
    print(f"    ↳ Tập Train : {len(train_ids)} ảnh -> {train_file.relative_to(PROJECT_ROOT)}")
    print(f"    ↳ Tập Val   : {len(val_ids)} ảnh -> {val_file.relative_to(PROJECT_ROOT)}")
    print("="*60)
    print("📌 LƯU Ý: Anh nhớ sửa đường dẫn đọc file trong các model trỏ về thư mục 'global_splits' nhé!")

if __name__ == "__main__":
    main()