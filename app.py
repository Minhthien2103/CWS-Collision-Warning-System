import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_MODELS = ["yolo", "centernet", "frcnn", "ssd", "hog_svm"]


def print_metrics(model_name, metrics):
    print("\n" + "=" * 70)
    print(f"Evaluation: {model_name.upper()}")
    print("=" * 70)

    if "mAP" in metrics:
        print(f"mAP          : {metrics['mAP']:.4f}")
    if "mIoU" in metrics:
        print(f"mIoU         : {metrics['mIoU']:.4f}")

    mae = metrics.get("distance_mae")
    rmse = metrics.get("distance_rmse")

    print(f"Distance MAE : {mae:.2f} m" if mae is not None else "Distance MAE : N/A")
    print(f"Distance RMSE: {rmse:.2f} m" if rmse is not None else "Distance RMSE: N/A")

    if "latency_ms" in metrics:
        print(f"Latency      : {metrics['latency_ms']:.2f} ms/img")
    if "fps" in metrics:
        print(f"FPS          : {metrics['fps']:.2f}")

    print("=" * 70)


def run_yolo_evaluation():
    from src.detection.yolo import constants as yolo_constants
    from src.detection.yolo.evaluate_model import evaluate_yolo_model, measure_latency
    from src.detection.yolo.prepare_kitti_data import get_kitti_train_config
    from src.detection.yolo.utils import read_user_config

    user_config = read_user_config()
    kitti_config = get_kitti_train_config()

    # Always evaluate on the prepared validation split.
    val_images_dir = kitti_config.processed_yolo_valid_path / "images"
    raw_label_dir = kitti_config.raw_labels_path
    calib_dir = kitti_config.raw_calib_path

    model_path = yolo_constants.DEFAULT_YOLO_BEST_PATH
    imgsz = getattr(yolo_constants, "YOLO_BEST_IMGSZ", 960)

    if not val_images_dir.exists():
        raise FileNotFoundError(
            f"Validation split not found: {val_images_dir}. "
            f"Run: python -m src.detection.yolo.prepare_kitti_data"
        )

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"YOLO checkpoint not found: {model_path}. "
            f"Copy Config_B best.pt to checkpoints/yolo/bestv2.pt."
        )

    metrics = evaluate_yolo_model(
        model_path=model_path,
        data_yaml=kitti_config.processed_yolo_config_file_path,
        val_images_dir=val_images_dir,
        raw_label_dir=raw_label_dir,
        calib_dir=calib_dir,
        conf_thresh=user_config.conf_thresh,
        iou_thresh=user_config.iou_thresh,
        imgsz=imgsz,
        device=user_config.device,
    )

    latency = measure_latency(
        model_path=model_path,
        val_images_dir=val_images_dir,
        imgsz=imgsz,
        device=user_config.device,
        conf_thresh=user_config.conf_thresh,
    )

    metrics.update(latency)
    print_metrics("yolo", metrics)

    return metrics


def run_centernet_evaluation():
    from src.detection.centernet.evaluate_model import (
        evaluate_centernet_model,
        measure_latency,
        DEFAULT_CENTERNET_BEST_PATH,
        DEFAULT_VAL_IMAGES_DIR,
        DEFAULT_LABEL_DIR,
        DEFAULT_CALIB_DIR,
    )
    from src.detection.yolo.utils import read_user_config

    user_config = read_user_config()

    if not DEFAULT_VAL_IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Validation images not found: {DEFAULT_VAL_IMAGES_DIR}. "
            f"Make sure KITTI data is placed under data/kitti/training/image_2/"
        )

    if not DEFAULT_CENTERNET_BEST_PATH.exists():
        raise FileNotFoundError(
            f"CenterNet checkpoint not found: {DEFAULT_CENTERNET_BEST_PATH}. "
            f"Train the model first or copy centernet_best_weights.pth to "
            f"checkpoints/centernet/"
        )

    metrics = evaluate_centernet_model(
        model_path=DEFAULT_CENTERNET_BEST_PATH,
        val_images_dir=DEFAULT_VAL_IMAGES_DIR,
        label_dir=DEFAULT_LABEL_DIR,
        calib_dir=DEFAULT_CALIB_DIR,
        conf_thresh=user_config.conf_thresh,
        iou_thresh=user_config.iou_thresh,
        device=user_config.device,
    )

    latency = measure_latency(
        model_path=DEFAULT_CENTERNET_BEST_PATH,
        val_images_dir=DEFAULT_VAL_IMAGES_DIR,
        conf_thresh=user_config.conf_thresh,
    )

    metrics.update(latency)
    print_metrics("centernet", metrics)

    return metrics


def run_universal_evaluation(model_name):
    model_name = model_name.lower()

    if model_name == "yolo":
        return run_yolo_evaluation()

    elif model_name == "centernet":
        return run_centernet_evaluation()
    
    elif model_name == 'svd':
        1
    
    elif model_name == 'frcnn':
        1
    
    elif model_name == 'hog':
        1

    raise NotImplementedError(
        f"Evaluation for {model_name} is not implemented yet. "
        f"Each model owner should provide its own evaluator on the same validation split."
    )


def make_output_path_for_model(output_path, model_name):
    if output_path is None:
        return None

    output_path = Path(output_path)

    if output_path.suffix:
        return str(
            output_path.with_name(
                f"{output_path.stem}_{model_name}{output_path.suffix}"
            )
        )

    output_path.mkdir(parents=True, exist_ok=True)
    return str(output_path / f"{model_name}_demo.mp4")


def run_demo(model_name, input_path, output_path=None):
    from src.demo.demo_video.demo_offline import run_video

    model_name = model_name.lower()

    if model_name == "all":
        for model in SUPPORTED_MODELS:
            model_output = make_output_path_for_model(output_path, model)
            try:
                run_video(
                    model_name=model,
                    input_path=input_path,
                    output_path=model_output,
                )
            except Exception as exc:
                print(f"Demo failed for {model}: {exc}")
        return

    final_output = output_path
    if output_path is not None:
        output_candidate = Path(output_path)
        if not output_candidate.suffix:
            final_output = make_output_path_for_model(output_path, model_name)

    run_video(
        model_name=model_name,
        input_path=input_path,
        output_path=final_output,
    )


def run_simulation(model_name, env_name):
    try:
        from src.demo.demo_nvidia.nvidia_env import run_simulation as _run_simulation
    except ImportError as exc:
        print(f"Simulation is not available: {exc}")
        return

    model_name = "yolo" if model_name == "all" else model_name
    _run_simulation(model_name=model_name)


def main():
    parser = argparse.ArgumentParser(description="Collision Warning System")

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["evaluate", "demo", "simulation"],
        help="Run mode",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=SUPPORTED_MODELS + ["all"],
        default="yolo",
        help="Model name",
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input video path",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output video path or output directory",
    )

    parser.add_argument(
        "--env",
        type=str,
        default="nvidia",
        help="Simulation environment",
    )

    args = parser.parse_args()

    if args.mode == "evaluate":
        if args.model == "all":
            for model in SUPPORTED_MODELS:
                try:
                    run_universal_evaluation(model)
                except Exception as exc:
                    print(f"Evaluation skipped for {model}: {exc}")
        else:
            run_universal_evaluation(args.model)

    elif args.mode == "demo":
        if args.input is None:
            raise ValueError("Demo mode requires --input video path.")

        run_demo(
            model_name=args.model,
            input_path=args.input,
            output_path=args.output,
        )

    elif args.mode == "simulation":
        run_simulation(
            model_name=args.model,
            env_name=args.env,
        )


if __name__ == "__main__":
    # python app.py --mode evaluate --model 'model_name'
    # python app.py --mode demo --model 'model_name' --input 'video_path' --output 'output_path'
    # python app.py --mode simulation --model 'model_name' --env nvidia (Chưa chạy được)
    main()