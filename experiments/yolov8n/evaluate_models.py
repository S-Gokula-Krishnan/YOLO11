"""Fair evaluation of YOLOv11n and YOLOv8n on val and test splits."""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = REPO_ROOT / "gate_COMBINED-1" / "data_abs.yaml"
DATASET_DIR = REPO_ROOT / "gate_COMBINED-1"
MODEL_A_PATH = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolo11n_gates" / "weights" / "best.pt"
MODEL_B_PATH = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolov8n_gates" / "weights" / "best.pt"
EVAL_OUTPUT_DIR = REPO_ROOT / "experiments" / "yolov8n" / "eval_artifacts"
REPORTS_DIR = REPO_ROOT / "reports"

CLASS_NAMES = ["green gate", "red gate"]
IMGSZ = 640
IOU_THRESH = 0.50


def load_ground_truth(split_dir: Path) -> Dict[str, List[Tuple[int, np.ndarray]]]:
    """Load YOLO-format ground-truth boxes converted to pixel xyxy coordinates."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    gt_by_image: Dict[str, List[Tuple[int, np.ndarray]]] = {}

    for img_path in sorted(img_dir.glob("*.*")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: List[Tuple[int, np.ndarray]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                boxes.append((cls_id, np.array([x1, y1, x2, y2], dtype=np.float32)))
        gt_by_image[str(img_path)] = boxes
    return gt_by_image


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def predict_split(
    model: YOLO,
    image_paths: List[str],
    min_conf: float = 0.05,
    iou_nms: float = IOU_THRESH,
) -> Dict[str, List[Tuple[int, float, np.ndarray]]]:
    """Run batched prediction once at low confidence so thresholds can be swept cleanly."""
    preds_by_image: Dict[str, List[Tuple[int, float, np.ndarray]]] = {}
    batch_size = 16
    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start : start + batch_size]
        results = model.predict(
            source=chunk,
            imgsz=IMGSZ,
            conf=min_conf,
            iou=iou_nms,
            device=0,
            verbose=False,
        )
        for img_path, res in zip(chunk, results):
            img_preds: List[Tuple[int, float, np.ndarray]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for c, s, b in zip(clss, confs, xyxy):
                    img_preds.append((int(c), float(s), b.astype(np.float32)))
            preds_by_image[img_path] = img_preds
    return preds_by_image


def match_predictions(
    gt_by_image: Dict[str, List[Tuple[int, np.ndarray]]],
    preds_by_image: Dict[str, List[Tuple[int, float, np.ndarray]]],
    conf_thresh: float,
    iou_thresh: float = IOU_THRESH,
) -> Dict[str, object]:
    """Perform greedy one-to-one box matching at IoU >= iou_thresh and compute P/R/F1."""
    tp = {0: 0, 1: 0}
    fp = {0: 0, 1: 0}
    fn = {0: 0, 1: 0}

    for img_path, gt_boxes in gt_by_image.items():
        gt_used = [False] * len(gt_boxes)
        preds = [p for p in preds_by_image.get(img_path, []) if p[1] >= conf_thresh]
        preds.sort(key=lambda item: item[1], reverse=True)

        for pred_cls, _, pred_box in preds:
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_cls, gt_box) in enumerate(gt_boxes):
                if gt_used[idx] or gt_cls != pred_cls:
                    continue
                iou = compute_iou(pred_box, gt_box)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                gt_used[best_idx] = True
                if pred_cls in tp:
                    tp[pred_cls] += 1
            else:
                if pred_cls in fp:
                    fp[pred_cls] += 1

        for idx, (gt_cls, _) in enumerate(gt_boxes):
            if not gt_used[idx] and gt_cls in fn:
                fn[gt_cls] += 1

    per_class = {}
    f1_values = []
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        c_tp, c_fp, c_fn = tp[cls_id], fp[cls_id], fn[cls_id]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_values.append(f1)
        per_class[cls_name] = {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
        }

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = float(np.mean(f1_values))

    return {
        "precision": round(micro_p * 100.0, 2),
        "recall": round(micro_r * 100.0, 2),
        "f1_score": round(micro_f1 * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "per_class": per_class,
        "counts": {"tp": total_tp, "fp": total_fp, "fn": total_fn},
    }


def tune_shared_confidence(
    gt_val: Dict[str, List[Tuple[int, np.ndarray]]],
    preds_a_val: Dict[str, List[Tuple[int, float, np.ndarray]]],
    preds_b_val: Dict[str, List[Tuple[int, float, np.ndarray]]],
) -> Tuple[float, Dict[str, float]]:
    """Tune confidence threshold on validation split (never test)."""
    thresholds = np.round(np.arange(0.15, 0.81, 0.01), 2)
    best_shared = 0.25
    best_shared_score = -1.0
    best_a = (0.25, -1.0)
    best_b = (0.25, -1.0)

    for conf in thresholds:
        res_a = match_predictions(gt_val, preds_a_val, float(conf), IOU_THRESH)
        res_b = match_predictions(gt_val, preds_b_val, float(conf), IOU_THRESH)
        if res_a["f1_score"] > best_a[1]:
            best_a = (float(conf), float(res_a["f1_score"]))
        if res_b["f1_score"] > best_b[1]:
            best_b = (float(conf), float(res_b["f1_score"]))
        combined = (float(res_a["macro_f1"]) + float(res_b["macro_f1"])) / 2.0
        if combined > best_shared_score:
            best_shared_score = combined
            best_shared = float(conf)

    return best_shared, {
        "shared_conf": best_shared,
        "yolo11n_individual_best_conf": best_a[0],
        "yolo11n_individual_best_val_f1": best_a[1],
        "yolov8n_individual_best_conf": best_b[0],
        "yolov8n_individual_best_val_f1": best_b[1],
    }


def run_ultralytics_val(model: YOLO, split: str, tag: str) -> Dict[str, object]:
    """Run Ultralytics val() at imgsz=640, iou=0.50 for mAP@50 and mAP@50-95."""
    res = model.val(
        data=str(DATA_YAML),
        split=split,
        imgsz=IMGSZ,
        batch=16,
        iou=IOU_THRESH,
        device=0,
        workers=2,
        plots=True,
        project=str(EVAL_OUTPUT_DIR),
        name=tag,
        exist_ok=True,
        verbose=False,
    )
    ap50 = [round(float(x) * 100.0, 2) for x in res.box.ap50]
    ap = [round(float(x) * 100.0, 2) for x in res.box.ap]
    p_cls = [round(float(x) * 100.0, 2) for x in res.box.p]
    r_cls = [round(float(x) * 100.0, 2) for x in res.box.r]
    f1_cls = [round(float(x) * 100.0, 2) for x in res.box.f1]
    return {
        "map50": round(float(res.box.map50) * 100.0, 2),
        "map50_95": round(float(res.box.map) * 100.0, 2),
        "ultralytics_precision": round(float(res.box.mp) * 100.0, 2),
        "ultralytics_recall": round(float(res.box.mr) * 100.0, 2),
        "per_class_ap50": dict(zip(CLASS_NAMES, ap50)),
        "per_class_ap50_95": dict(zip(CLASS_NAMES, ap)),
        "per_class_p_curve_opt": dict(zip(CLASS_NAMES, p_cls)),
        "per_class_r_curve_opt": dict(zip(CLASS_NAMES, r_cls)),
        "per_class_f1_curve_opt": dict(zip(CLASS_NAMES, f1_cls)),
        "eval_dir": str(res.save_dir),
    }


def benchmark_runtime(model_path: Path, sample_images: List[str], conf_thresh: float) -> Dict[str, float]:
    """Measure file size, params, GPU inference latency (ms), FPS, and peak GPU memory (MB)."""
    model = YOLO(str(model_path))
    params_count = sum(p.numel() for p in model.model.parameters())
    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)

    imgs_bgr = [cv2.imread(p) for p in sample_images[:50]]
    imgs_bgr = [im for im in imgs_bgr if im is not None]

    # Warmup
    for i in range(30):
        model.predict(
            source=imgs_bgr[i % len(imgs_bgr)],
            imgsz=IMGSZ,
            conf=conf_thresh,
            iou=IOU_THRESH,
            device=0,
            verbose=False,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    latencies_ms = []
    for i in range(100):
        frame = imgs_bgr[i % len(imgs_bgr)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(
            source=frame,
            imgsz=IMGSZ,
            conf=conf_thresh,
            iou=IOU_THRESH,
            device=0,
            verbose=False,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    peak_mem_mb = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)

    return {
        "model_size_mb": round(size_mb, 2),
        "params": int(params_count),
        "params_millions": round(params_count / 1e6, 2),
        "inference_ms_mean": round(mean_ms, 2),
        "inference_ms_median": round(p50_ms, 2),
        "inference_ms_p95": round(p95_ms, 2),
        "fps": round(fps, 1),
        "gpu_memory_mb": round(peak_mem_mb, 2),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for fair evaluation and runtime benchmark.")
    for p in (MODEL_A_PATH, MODEL_B_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Model weights not found: {p}")

    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ground truth for val and test splits...")
    gt_val = load_ground_truth(DATASET_DIR / "valid")
    gt_test = load_ground_truth(DATASET_DIR / "test")
    val_imgs = list(gt_val.keys())
    test_imgs = list(gt_test.keys())

    model_a = YOLO(str(MODEL_A_PATH))
    model_b = YOLO(str(MODEL_B_PATH))

    print("Running validation predictions for confidence threshold tuning...")
    preds_a_val = predict_split(model_a, val_imgs)
    preds_b_val = predict_split(model_b, val_imgs)
    shared_conf, tuning_info = tune_shared_confidence(gt_val, preds_a_val, preds_b_val)
    print(f"Tuned shared confidence threshold on val: {shared_conf:.2f} (info: {tuning_info})")

    print("Running test predictions (ONCE, frozen threshold)...")
    preds_a_test = predict_split(model_a, test_imgs)
    preds_b_test = predict_split(model_b, test_imgs)

    results = {
        "settings": {
            "imgsz": IMGSZ,
            "iou_threshold": IOU_THRESH,
            "conf_threshold": shared_conf,
            "tuning_info": tuning_info,
            "gpu": torch.cuda.get_device_name(0),
        },
        "models": {},
    }

    for name, m_path, model_obj, p_val, p_test in [
        ("YOLOv11n", MODEL_A_PATH, model_a, preds_a_val, preds_a_test),
        ("YOLOv8n", MODEL_B_PATH, model_b, preds_b_val, preds_b_test),
    ]:
        print(f"\nEvaluating {name}...")
        val_box = match_predictions(gt_val, p_val, shared_conf, IOU_THRESH)
        val_ultra = run_ultralytics_val(model_obj, "val", f"{name.lower()}_val")

        test_box = match_predictions(gt_test, p_test, shared_conf, IOU_THRESH)
        test_ultra = run_ultralytics_val(model_obj, "test", f"{name.lower()}_test")

        runtime = benchmark_runtime(m_path, test_imgs, shared_conf)

        results["models"][name] = {
            "weights_path": str(m_path),
            "val": {**val_box, **val_ultra},
            "test": {**test_box, **test_ultra},
            "runtime": runtime,
        }

    out_json = REPORTS_DIR / "metrics_comparison.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation metrics to: {out_json}")


if __name__ == "__main__":
    main()
