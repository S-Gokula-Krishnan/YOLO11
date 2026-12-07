"""Generate comparison tables, CSV, and diagnostic plots for YOLOv8n vs YOLOv11n."""

import csv
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluate_models import (
    CLASS_NAMES,
    DATASET_DIR,
    IOU_THRESH,
    MODEL_A_PATH,
    MODEL_B_PATH,
    compute_iou,
    load_ground_truth,
    predict_split,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
APP_PLOTS_DIR = REPO_ROOT / "experiments" / "yolov8n" / "static" / "plots"
V8_RUN_DIR = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolov8n_gates"
V11_RUN_DIR = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolo11n_gates"


def pick_winner(val_11: float, val_8: float, higher_is_better: bool = True, tol: float = 1e-6) -> str:
    """Determine winner label for comparison table."""
    if abs(val_11 - val_8) <= tol:
        return "Tie"
    if higher_is_better:
        return "YOLOv8n" if val_8 > val_11 else "YOLOv11n"
    return "YOLOv8n" if val_8 < val_11 else "YOLOv11n"


def plot_training_losses(results_csv: Path, out_path: Path) -> Dict[str, float]:
    """Plot YOLOv8n training vs validation loss curves and return summary stats."""
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor="#0F2344")
    loss_pairs = [
        ("train/box_loss", "val/box_loss", "Box Loss"),
        ("train/cls_loss", "val/cls_loss", "Class Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
    ]
    for ax, (tr_col, val_col, title) in zip(axes, loss_pairs):
        ax.set_facecolor("#152D54")
        ax.plot(df["epoch"], df[tr_col], label="Train", color="#00B2BE", linewidth=2)
        ax.plot(df["epoch"], df[val_col], label="Validation", color="#FF8C42", linewidth=2)
        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", color="#CBD5E1")
        ax.set_ylabel("Loss", color="#CBD5E1")
        ax.tick_params(colors="#CBD5E1")
        ax.grid(True, alpha=0.2, color="#94A3B8")
        ax.legend(facecolor="#0F2344", edgecolor="#00B2BE", labelcolor="white")

    fig.suptitle("YOLOv8n Training vs Validation Loss Curves", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    best_idx = df["metrics/mAP50-95(B)"].idxmax()
    return {
        "total_epochs": int(df["epoch"].max()),
        "best_epoch": int(df.loc[best_idx, "epoch"]),
        "final_train_box_loss": round(float(df["train/box_loss"].iloc[-1]), 4),
        "final_val_box_loss": round(float(df["val/box_loss"].iloc[-1]), 4),
        "min_val_box_loss": round(float(df["val/box_loss"].min()), 4),
        "final_train_cls_loss": round(float(df["train/cls_loss"].iloc[-1]), 4),
        "final_val_cls_loss": round(float(df["val/cls_loss"].iloc[-1]), 4),
        "min_val_cls_loss": round(float(df["val/cls_loss"].min()), 4),
    }


def plot_side_by_side_comparison(metrics: Dict, out_path: Path) -> None:
    """Create a side-by-side comparison bar chart for test metrics and speed."""
    m11 = metrics["models"]["YOLOv11n"]
    m8 = metrics["models"]["YOLOv8n"]
    t11, t8 = m11["test"], m8["test"]
    r11, r8 = m11["runtime"], m8["runtime"]

    labels = [
        "Precision",
        "Recall",
        "F1-score",
        "Macro-F1",
        "mAP@50",
        "mAP@50-95",
        "Green AP@50",
        "Red AP@50",
    ]
    v11 = [
        t11["precision"],
        t11["recall"],
        t11["f1_score"],
        t11["macro_f1"],
        t11["map50"],
        t11["map50_95"],
        t11["per_class_ap50"]["green gate"],
        t11["per_class_ap50"]["red gate"],
    ]
    v8 = [
        t8["precision"],
        t8["recall"],
        t8["f1_score"],
        t8["macro_f1"],
        t8["map50"],
        t8["map50_95"],
        t8["per_class_ap50"]["green gate"],
        t8["per_class_ap50"]["red gate"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.4, 1]}, facecolor="#0F2344")

    x = np.arange(len(labels))
    w = 0.36
    ax1.set_facecolor("#152D54")
    b1 = ax1.bar(x - w / 2, v11, w, label="YOLOv11n", color="#64748B")
    b2 = ax1.bar(x + w / 2, v8, w, label="YOLOv8n", color="#00B2BE")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", color="#E2E8F0")
    ax1.set_ylabel("Score (%)", color="#E2E8F0")
    ax1.set_title("Test Split Detection Performance (%)", color="white", fontweight="bold")
    ax1.tick_params(colors="#CBD5E1")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(facecolor="#0F2344", edgecolor="#00B2BE", labelcolor="white")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", color="white", fontsize=8)

    ax2.set_facecolor("#152D54")
    rt_labels = ["FPS", "Latency (ms)"]
    rt_11 = [r11["fps"], r11["inference_ms_mean"]]
    rt_8 = [r8["fps"], r8["inference_ms_mean"]]
    x2 = np.arange(len(rt_labels))
    b3 = ax2.bar(x2 - w / 2, rt_11, w, label="YOLOv11n", color="#64748B")
    b4 = ax2.bar(x2 + w / 2, rt_8, w, label="YOLOv8n", color="#00B2BE")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rt_labels, color="#E2E8F0")
    ax2.set_title("GPU Runtime Benchmark", color="white", fontweight="bold")
    ax2.tick_params(colors="#CBD5E1")
    ax2.grid(axis="y", alpha=0.2)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", color="white", fontsize=9)

    fig.suptitle("YOLOv11n vs YOLOv8n — TRITON AUV Gate Detection", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_prediction_examples(
    model_path: Path,
    split_name: str,
    conf_thresh: float,
    out_path: Path,
) -> None:
    """Create a 3x2 visual grid of Correct (TP), False Positive (FP), and False Negative (FN) examples."""
    gt_map = load_ground_truth(DATASET_DIR / ("valid" if split_name == "val" else "test"))
    model = YOLO(str(model_path))
    preds_map = predict_split(model, list(gt_map.keys()), min_conf=conf_thresh, iou_nms=IOU_THRESH)

    correct_imgs: List[Tuple[str, int, int, int]] = []
    fp_imgs: List[Tuple[str, int, int, int]] = []
    fn_imgs: List[Tuple[str, int, int, int]] = []

    for img_path, gts in gt_map.items():
        preds = preds_map.get(img_path, [])
        gt_used = [False] * len(gts)
        tp_cnt, fp_cnt = 0, 0
        for p_cls, _, p_box in sorted(preds, key=lambda x: x[1], reverse=True):
            best_i, best_idx = 0.0, -1
            for idx, (g_cls, g_box) in enumerate(gts):
                if gt_used[idx] or g_cls != p_cls:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou >= IOU_THRESH and iou > best_i:
                    best_i, best_idx = iou, idx
            if best_idx >= 0:
                gt_used[best_idx] = True
                tp_cnt += 1
            else:
                fp_cnt += 1
        fn_cnt = gt_used.count(False)

        if fp_cnt == 0 and fn_cnt == 0 and tp_cnt > 0:
            correct_imgs.append((img_path, tp_cnt, fp_cnt, fn_cnt))
        if fp_cnt > 0:
            fp_imgs.append((img_path, tp_cnt, fp_cnt, fn_cnt))
        if fn_cnt > 0:
            fn_imgs.append((img_path, tp_cnt, fp_cnt, fn_cnt))

    fp_imgs.sort(key=lambda x: x[2], reverse=True)
    fn_imgs.sort(key=lambda x: x[3], reverse=True)

    rows = [
        ("Correct (TP)", correct_imgs[:2]),
        ("False Positive (FP)", fp_imgs[:2]),
        ("False Negative (FN)", fn_imgs[:2]),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(12, 14), facecolor="#0F2344")
    for r_idx, (cat_name, items) in enumerate(rows):
        for c_idx in range(2):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#152D54")
            ax.axis("off")
            if c_idx >= len(items):
                ax.set_title(f"{cat_name}: None found", color="#CBD5E1", fontsize=11)
                continue
            img_path, tp_c, fp_c, fn_c = items[c_idx]
            img = cv2.imread(img_path)
            # Draw GT in dashed-like thin yellow/white and predictions in green/red
            for g_cls, g_box in gt_map[img_path]:
                x1, y1, x2, y2 = map(int, g_box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
            for p_cls, p_conf, p_box in preds_map.get(img_path, []):
                x1, y1, x2, y2 = map(int, p_box)
                color = (0, 230, 118) if p_cls == 0 else (68, 68, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                lbl = f"{CLASS_NAMES[p_cls]} {p_conf*100:.0f}%"
                cv2.putText(img, lbl, (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            short_name = Path(img_path).name[:28]
            ax.set_title(
                f"{cat_name} | {short_name}\nTP={tp_c} FP={fp_c} FN={fn_c} (Cyan=GT, Green/Red=Pred)",
                color="white",
                fontsize=9.5,
            )

    fig.suptitle(f"YOLOv8n {split_name.upper()} Predictions (Correct, FP, FN)", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def copy_ultralytics_plots() -> None:
    """Copy key Ultralytics training and evaluation plots into reports/plots and app static/plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    APP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = {
        "yolov8n_pr_curve.png": [
            REPO_ROOT / "experiments" / "yolov8n" / "eval_artifacts" / "yolov8n_val" / "BoxPR_curve.png",
            V8_RUN_DIR / "BoxPR_curve.png",
        ],
        "yolov8n_f1_curve.png": [
            REPO_ROOT / "experiments" / "yolov8n" / "eval_artifacts" / "yolov8n_val" / "BoxF1_curve.png",
            V8_RUN_DIR / "BoxF1_curve.png",
        ],
        "yolov8n_confusion_matrix.png": [
            REPO_ROOT / "experiments" / "yolov8n" / "eval_artifacts" / "yolov8n_val" / "confusion_matrix.png",
            V8_RUN_DIR / "confusion_matrix.png",
        ],
        "yolov8n_test_confusion_matrix.png": [
            REPO_ROOT / "experiments" / "yolov8n" / "eval_artifacts" / "yolov8n_test" / "confusion_matrix.png",
        ],
        "yolov8n_results.png": [V8_RUN_DIR / "results.png"],
    }
    for dest_name, src_list in candidates.items():
        for src in src_list:
            if src.exists():
                shutil.copy2(src, PLOTS_DIR / dest_name)
                shutil.copy2(src, APP_PLOTS_DIR / dest_name)
                break


def sync_custom_plots_to_app() -> None:
    """Mirror all generated plots from reports/plots into app static/plots."""
    APP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for png in PLOTS_DIR.glob("*.png"):
        shutil.copy2(png, APP_PLOTS_DIR / png.name)


def save_csv_and_markdown(metrics: Dict, train_stats: Dict[str, float]) -> None:
    """Write reports/metrics_comparison.csv and reports/YOLOv8n_vs_YOLOv11n_Comparison.md."""
    m11 = metrics["models"]["YOLOv11n"]
    m8 = metrics["models"]["YOLOv8n"]
    settings = metrics["settings"]

    def build_rows(split: str) -> List[Tuple[str, str, str, str]]:
        s11, s8 = m11[split], m8[split]
        r11, r8 = m11["runtime"], m8["runtime"]
        rows = [
            ("Precision", f"{s11['precision']:.2f}%", f"{s8['precision']:.2f}%", pick_winner(s11["precision"], s8["precision"])),
            ("Recall", f"{s11['recall']:.2f}%", f"{s8['recall']:.2f}%", pick_winner(s11["recall"], s8["recall"])),
            ("F1-score", f"{s11['f1_score']:.2f}%", f"{s8['f1_score']:.2f}%", pick_winner(s11["f1_score"], s8["f1_score"])),
            ("Macro-F1", f"{s11['macro_f1']:.2f}%", f"{s8['macro_f1']:.2f}%", pick_winner(s11["macro_f1"], s8["macro_f1"])),
            ("mAP@50", f"{s11['map50']:.2f}%", f"{s8['map50']:.2f}%", pick_winner(s11["map50"], s8["map50"])),
            ("mAP@50-95", f"{s11['map50_95']:.2f}%", f"{s8['map50_95']:.2f}%", pick_winner(s11["map50_95"], s8["map50_95"])),
            (
                "Green Gate AP@50",
                f"{s11['per_class_ap50']['green gate']:.2f}%",
                f"{s8['per_class_ap50']['green gate']:.2f}%",
                pick_winner(s11["per_class_ap50"]["green gate"], s8["per_class_ap50"]["green gate"]),
            ),
            (
                "Red Gate AP@50",
                f"{s11['per_class_ap50']['red gate']:.2f}%",
                f"{s8['per_class_ap50']['red gate']:.2f}%",
                pick_winner(s11["per_class_ap50"]["red gate"], s8["per_class_ap50"]["red gate"]),
            ),
            (
                "Green Gate AP@50-95",
                f"{s11['per_class_ap50_95']['green gate']:.2f}%",
                f"{s8['per_class_ap50_95']['green gate']:.2f}%",
                pick_winner(s11["per_class_ap50_95"]["green gate"], s8["per_class_ap50_95"]["green gate"]),
            ),
            (
                "Red Gate AP@50-95",
                f"{s11['per_class_ap50_95']['red gate']:.2f}%",
                f"{s8['per_class_ap50_95']['red gate']:.2f}%",
                pick_winner(s11["per_class_ap50_95"]["red gate"], s8["per_class_ap50_95"]["red gate"]),
            ),
            ("Inference (ms)", f"{r11['inference_ms_mean']:.2f}", f"{r8['inference_ms_mean']:.2f}", pick_winner(r11["inference_ms_mean"], r8["inference_ms_mean"], higher_is_better=False)),
            ("FPS", f"{r11['fps']:.1f}", f"{r8['fps']:.1f}", pick_winner(r11["fps"], r8["fps"])),
            ("Model size (MB)", f"{r11['model_size_mb']:.2f}", f"{r8['model_size_mb']:.2f}", pick_winner(r11["model_size_mb"], r8["model_size_mb"], higher_is_better=False)),
            ("Params (M)", f"{r11['params_millions']:.2f}", f"{r8['params_millions']:.2f}", pick_winner(r11["params_millions"], r8["params_millions"], higher_is_better=False)),
        ]
        return rows

    test_rows = build_rows("test")
    val_rows = build_rows("val")

    csv_path = REPORTS_DIR / "metrics_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Split", "Metric", "YOLOv11n", "YOLOv8n", "Winner"])
        for split_lbl, rows in [("test", test_rows), ("val", val_rows)]:
            for metric_name, v11, v8, w in rows:
                writer.writerow([split_lbl, metric_name, v11, v8, w])

    # Determine overall test winner based on key detection metrics
    t11, t8 = m11["test"], m8["test"]
    v8_wins = sum([
        t8["map50"] > t11["map50"],
        t8["map50_95"] > t11["map50_95"],
        t8["f1_score"] > t11["f1_score"],
        t8["macro_f1"] > t11["macro_f1"],
    ])
    recommended = "YOLOv8n" if v8_wins >= 3 else ("YOLOv11n" if v8_wins <= 1 else ("YOLOv8n" if t8["map50_95"] >= t11["map50_95"] else "YOLOv11n"))

    def md_table(rows: List[Tuple[str, str, str, str]]) -> str:
        lines = [
            "| Metric           | YOLOv11n | YOLOv8n | Winner |",
            "|------------------|----------|---------|--------|",
        ]
        for k, a, b, w in rows:
            lines.append(f"| {k:<16} | {a:<8} | {b:<7} | {w:<6} |")
        return "\n".join(lines)

    md = f"""# YOLOv8n vs YOLOv11n — TRITON AUV Underwater Gate Detection Comparison

## Evaluation Settings (Identical for Both Models)
- **GPU**: {settings['gpu']}
- **Image Size (`imgsz`)**: {settings['imgsz']}
- **IoU Threshold**: {settings['iou_threshold']:.2f} (one-to-one greedy matching for Precision / Recall / F1)
- **Confidence Threshold**: {settings['conf_threshold']:.2f} (tuned on `val`, frozen for `test`)
- **Dataset**: `gate_COMBINED-1` (`train`: 2,288, `valid`: 327, `test`: 163; classes: `0: green gate`, `1: red gate`)

> **Data Leakage Audit Note**: Exact MD5 duplicates across splits = 0 and same `.rf.` source stem across splits = 0, but perceptual hashing (`dHash(8)`) found adjacent video frames / color-balanced variants across splits (`55/327` val and `18/163` test images at `dHash=0` vs train; `281/327` val and `144/163` test at `dHash <= 5`). Splits were kept untouched per project rules.

## Test Split Comparison (Final Held-Out Results)
{md_table(test_rows)}

## Validation Split Comparison
{md_table(val_rows)}

## Per-Class Precision, Recall, F1 at Operating Point (conf={settings['conf_threshold']:.2f}, IoU={settings['iou_threshold']:.2f})
| Split | Model    | Class      | Precision | Recall | F1-score | AP@50 | AP@50-95 |
|-------|----------|------------|-----------|--------|----------|-------|----------|
| Test  | YOLOv11n | green gate | {t11['per_class']['green gate']['precision']:.2f}% | {t11['per_class']['green gate']['recall']:.2f}% | {t11['per_class']['green gate']['f1']:.2f}% | {t11['per_class_ap50']['green gate']:.2f}% | {t11['per_class_ap50_95']['green gate']:.2f}% |
| Test  | YOLOv11n | red gate   | {t11['per_class']['red gate']['precision']:.2f}% | {t11['per_class']['red gate']['recall']:.2f}% | {t11['per_class']['red gate']['f1']:.2f}% | {t11['per_class_ap50']['red gate']:.2f}% | {t11['per_class_ap50_95']['red gate']:.2f}% |
| Test  | YOLOv8n  | green gate | {t8['per_class']['green gate']['precision']:.2f}% | {t8['per_class']['green gate']['recall']:.2f}% | {t8['per_class']['green gate']['f1']:.2f}% | {t8['per_class_ap50']['green gate']:.2f}% | {t8['per_class_ap50_95']['green gate']:.2f}% |
| Test  | YOLOv8n  | red gate   | {t8['per_class']['red gate']['precision']:.2f}% | {t8['per_class']['red gate']['recall']:.2f}% | {t8['per_class']['red gate']['f1']:.2f}% | {t8['per_class_ap50']['red gate']:.2f}% | {t8['per_class_ap50_95']['red gate']:.2f}% |

## YOLOv8n Training Analysis
- **Epochs Run**: {train_stats['total_epochs']} (best checkpoint at epoch {train_stats['best_epoch']})
- **Train vs Val Box Loss**: final train `{train_stats['final_train_box_loss']}` vs final val `{train_stats['final_val_box_loss']}` (min val `{train_stats['min_val_box_loss']}`)
- **Train vs Val Class Loss**: final train `{train_stats['final_train_cls_loss']}` vs final val `{train_stats['final_val_cls_loss']}` (min val `{train_stats['min_val_cls_loss']}`)
- **Runtime Peak GPU Memory**: YOLOv11n `{m11['runtime']['gpu_memory_mb']} MB` vs YOLOv8n `{m8['runtime']['gpu_memory_mb']} MB`

## Recommendation for TRITON (Jetson Orin Nano 4GB)
- **Best Performing Model (by Test Results)**: **{recommended}**
- Next step on Jetson Orin Nano: generate the TensorRT FP16 `.engine` directly on the Jetson from `deploy/best_model.onnx` using `trtexec --onnx=best_model.onnx --saveEngine=best_model.engine --fp16`.

## Saved Plots
- `reports/plots/yolov8n_loss_curves.png`
- `reports/plots/yolov8n_pr_curve.png`
- `reports/plots/yolov8n_f1_curve.png`
- `reports/plots/yolov8n_confusion_matrix.png`
- `reports/plots/yolov8n_val_examples.png`
- `reports/plots/yolov8n_test_examples.png`
- `reports/plots/model_comparison_chart.png`
"""
    (REPORTS_DIR / "YOLOv8n_vs_YOLOv11n_Comparison.md").write_text(md, encoding="utf-8")


def main() -> None:
    metrics_path = REPORTS_DIR / "metrics_comparison.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Run evaluate_models.py first: {metrics_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    conf_thresh = float(metrics["settings"]["conf_threshold"])

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    copy_ultralytics_plots()
    train_stats = plot_training_losses(V8_RUN_DIR / "results.csv", PLOTS_DIR / "yolov8n_loss_curves.png")
    plot_side_by_side_comparison(metrics, PLOTS_DIR / "model_comparison_chart.png")
    draw_prediction_examples(MODEL_B_PATH, "val", conf_thresh, PLOTS_DIR / "yolov8n_val_examples.png")
    draw_prediction_examples(MODEL_B_PATH, "test", conf_thresh, PLOTS_DIR / "yolov8n_test_examples.png")
    sync_custom_plots_to_app()
    save_csv_and_markdown(metrics, train_stats)
    print("Comparison report and plots generated successfully.")


if __name__ == "__main__":
    main()
