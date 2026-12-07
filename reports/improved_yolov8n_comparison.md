# Improved YOLOv8n comparison

Validation-selected confidence threshold: **0.3313**. Test was evaluated once at this frozen threshold.
Original test metrics are carried forward from the existing baseline report; baseline confidence metadata was not recorded.

| Metric | Original | Improved v1 | Target | Met? |
|---|---:|---:|---:|:---:|
| Precision | 86.42 | 86.73 | ≥91% | No |
| Recall | 83.18 | 82.29 | ≥88% | No |
| F1-score | 84.77 | 84.43 | ≥89% | No |
| Macro-F1 | N/A | 84.43 | ≥89% | No |
| mAP@50 | 86.98 | 81.84 | ≥92% | No |
| mAP@50–95 | 81.12 | 77.05 | ≥86% | No |
| mAP@75 | 82.44 | 78.98 | ≥87% | No |
| Green gate AP50 | 88.18 | 81.98 | ≥93% | No |
| Red gate AP50 | 85.77 | 81.70 | ≥91% | No |
| Green gate F1 | 86.04 | 85.48 | ≥90% | No |
| Red gate F1 | 83.50 | 83.38 | ≥88% | No |
| Inference (ms) | 4.05 | 3.87 | ≤5 ms | Yes |
| FPS (pipeline) | N/A | 191.75 | ≥150 | Yes |
| Model size (MB) | 23.37 | 5.97 | ≤25 MB | Yes |

Best checkpoint: `E:\yolov11_gate_detection\runs\detect\gate_detection\yolov8n_gates_improved_v1\weights\best.pt`
Test output: `E:\yolov11_gate_detection\experiments\yolov8n\eval_artifacts\yolov8n_improved_v1_test_final`

Comparison limit: The original test report does not include its confidence threshold. Candidate test scores use the validation-frozen threshold of 0.3313; mAP reflects that cutoff, so mAP is not a like-for-like comparison. The test set was not rerun.

Fine-tune v1 reached 90.52% mAP@50 and 83.73% mAP@50–95 on validation at epoch 74, slightly above the baseline validation run (90.18% / 83.53%). On the one-pass held-out evaluation at confidence 0.3313, v1 measured 84.43% F1 versus the stored baseline 84.77%; the candidate was not promoted. Its threshold-dependent metrics and mAP are reported as measured, with the baseline-threshold limitation above.
