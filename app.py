import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.demo.demo_offline import run_video

SUPPORTED_MODELS = ["yolo", "centernet", "frcnn", "ssd", "hog_svm"]

def main():
    parser = argparse.ArgumentParser(description="CWS Application - Video Demo Only")
    
    parser.add_argument(
        "--model", type=str, required=True, choices=SUPPORTED_MODELS,
        help="Chọn model detection để chạy demo"
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Đường dẫn file video đầu vào"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Đường dẫn file video đầu ra (tùy chọn)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.3,
        help="Ngưỡng Confidence (mặc định 0.3)"
    )

    args = parser.parse_args()

    print(f"\n🚀 Khởi động Demo CWS với model: {args.model.upper()}")
    run_video(
        model_name=args.model,
        input_path=args.input,
        output_path=args.output,
        confidence_threshold=args.conf
    )

if __name__ == "__main__":
    main()