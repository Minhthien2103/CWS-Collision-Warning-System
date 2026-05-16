import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import sys

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter


def count_classes_from_split(data_dir, split_name, class_names):
    """
    Đọc danh sách image_ids từ thư mục global_splits và đếm số lượng vật thể 
    từ thư mục label_2 của KITTI.
    """
    # Đường dẫn tới file txt chứa danh sách ID (train_ids.txt hoặc val_ids.txt)
    split_file = os.path.join(data_dir, 'global_splits', f'{split_name}_ids.txt')
    
    # Theo cấu trúc chuẩn của KITTI, toàn bộ nhãn (cả train/val) đều nằm chung trong training/label_2
    label_dir = os.path.join(data_dir, 'training', 'label_2')
    
    counts = {cls: 0 for cls in class_names}
    
    if not os.path.exists(split_file):
        print(f"[!] LỖI: Không tìm thấy file {split_file}")
        return counts
        
    # Đọc tất cả ID trong file split
    with open(split_file, 'r') as f:
        image_ids = [line.strip() for line in f.readlines() if line.strip()]
        
    # Duyệt qua từng ID để mở file label tương ứng
    for img_id in image_ids:
        label_file = os.path.join(label_dir, f"{img_id}.txt")
        if not os.path.exists(label_file):
            continue
            
        with open(label_file, 'r') as lf:
            for line in lf:
                cls_name = line.split()[0]
                if cls_name in counts:
                    counts[cls_name] += 1
                    
    return counts


def plot_dataset_distribution(train_counts, val_counts, class_names):
    """
    Vẽ biểu đồ cột ghép (Grouped Bar Chart) so sánh Train và Val.
    """
    train_values = [train_counts[cls] for cls in class_names]
    val_values = [val_counts[cls] for cls in class_names]
    
    x = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - width/2, train_values, width, label='Train Split', color='#4C72B0', edgecolor='black')
    rects2 = ax.bar(x + width/2, val_values, width, label='Validation Split', color='#DD8452', edgecolor='black')

    ax.set_ylabel('Số lượng vật thể (Instances)', fontsize=12, fontweight='bold')
    ax.set_title('Phân bố số lượng các lớp trong bộ dữ liệu KITTI (Train vs Val)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.legend(fontsize=11)
    
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{int(height)}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), 
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10)

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    # Lưu file ảnh ngay tại thư mục code đang chạy
    plt.savefig('kitti_class_distribution.png', dpi=300) 
    print("[*] Đã lưu biểu đồ thành công: kitti_class_distribution.png")
    plt.show()


if __name__ == '__main__':
    PLOT_DIR = r"D:\STUDY\Minh_Thien_UIT\HK_4\CS231\Do_an\CWS-Collision-Warning-System\data\kitti"
    
    class_names = ['Car', 'Van', 'Truck', 'Pedestrian', 'Cyclist']

    train_counts = count_classes_from_split(PLOT_DIR, 'train', class_names)
    val_counts   = count_classes_from_split(PLOT_DIR, 'val', class_names)

    # train_counts = {'Car': 22500, 'Van': 2100, 'Truck': 850, 'Pedestrian': 3500, 'Cyclist': 1200} # Đổi thành số thật của nhóm
    # val_counts   = {'Car': 6200,  'Van': 650,  'Truck': 220, 'Pedestrian': 980,  'Cyclist': 350}  # Đổi thành số thật của nhóm

    plot_dataset_distribution(train_counts, val_counts, class_names)