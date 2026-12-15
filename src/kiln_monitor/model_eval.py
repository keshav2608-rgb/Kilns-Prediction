"""Rotated-IoU threshold sweep, F1, TP/FP/FN, and regional error analysis (Module 5)."""

from collections import defaultdict

from .audit import CLASSES
from .inference import polygon_iou


def parse_yolo_obb_line(line, width=128.0, height=128.0):
    """Parse a normalised `cls x1 y1 ... x4 y4` line into pixel coordinates."""
    parts = line.strip().split()
    if len(parts) != 9:
        raise ValueError(f"Expected 9 tokens in YOLO-OBB line, got {len(parts)}")
    cls_id = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    corners = [(coords[i] * width, coords[i + 1] * height) for i in range(0, 8, 2)]
    return cls_id, corners


def evaluate_predictions_at_thresholds(
    samples,
    thresholds=(0.10, 0.20, 0.25, 0.35, 0.50, 0.65),
    iou_threshold=0.50,
):
    """Evaluate TP/FP/FN, Precision, Recall, F1, and mean Rotated IoU across confidence cutoffs.

    Each item in `samples` must contain:
      - `image_name`: str
      - `state_iso`: str
      - `ground_truth`: list of (cls_id, pixel_corners)
      - `predictions`: list of {"class_id": int, "confidence": float, "pixel_corners": list}
    """
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError("iou_threshold must lie in (0, 1]")

    results = {}
    for conf_thresh in thresholds:
        tp = fp = fn = 0
        matched_ious = []
        per_class = {
            name: {"tp": 0, "fp": 0, "fn": 0, "matched_ious": []}
            for name in CLASSES.values()
        }
        per_state = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tiles": 0, "neg_tiles": 0, "neg_tiles_with_fp": 0})
        neg_tiles_total = 0
        neg_tiles_with_fp = 0

        for sample in samples:
            gts = sample["ground_truth"]
            preds = sorted(
                [p for p in sample["predictions"] if p["confidence"] >= conf_thresh],
                key=lambda p: p["confidence"],
                reverse=True,
            )
            state = sample.get("state_iso") or "UNKNOWN"
            st = per_state[state]
            st["tiles"] += 1
            if not gts:
                neg_tiles_total += 1
                st["neg_tiles"] += 1
                if preds:
                    neg_tiles_with_fp += 1
                    st["neg_tiles_with_fp"] += 1

            matched_gt = set()
            for pred in preds:
                p_cls = int(pred["class_id"])
                p_name = CLASSES.get(p_cls, str(p_cls))
                best_idx = None
                best_iou = 0.0
                for gt_idx, (g_cls, g_poly) in enumerate(gts):
                    if gt_idx in matched_gt or g_cls != p_cls:
                        continue
                    iou_val = polygon_iou(pred["pixel_corners"], g_poly)
                    if iou_val >= iou_threshold and iou_val > best_iou:
                        best_iou = iou_val
                        best_idx = gt_idx
                if best_idx is not None:
                    matched_gt.add(best_idx)
                    tp += 1
                    st["tp"] += 1
                    per_class[p_name]["tp"] += 1
                    matched_ious.append(best_iou)
                    per_class[p_name]["matched_ious"].append(best_iou)
                else:
                    fp += 1
                    st["fp"] += 1
                    per_class[p_name]["fp"] += 1

            for gt_idx, (g_cls, _) in enumerate(gts):
                if gt_idx not in matched_gt:
                    fn += 1
                    st["fn"] += 1
                    per_class[CLASSES.get(g_cls, str(g_cls))]["fn"] += 1

        def _prf(t_pos, f_pos, f_neg, ious=None):
            prec = t_pos / (t_pos + f_pos) if (t_pos + f_pos) > 0 else 0.0
            rec = t_pos / (t_pos + f_neg) if (t_pos + f_neg) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            summary = {
                "tp": t_pos,
                "fp": f_pos,
                "fn": f_neg,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
            if ious is not None:
                summary["mean_rotated_iou"] = round(sum(ious) / len(ious), 4) if ious else None
            return summary

        agg = _prf(tp, fp, fn, matched_ious)
        agg["negative_tiles"] = neg_tiles_total
        agg["negative_tiles_with_unmatched_preds"] = neg_tiles_with_fp
        agg["negative_tile_unmatched_rate"] = (
            round(neg_tiles_with_fp / neg_tiles_total, 4) if neg_tiles_total else None
        )
        agg["per_class"] = {
            cname: _prf(vals["tp"], vals["fp"], vals["fn"], vals["matched_ious"])
            for cname, vals in per_class.items()
        }
        agg["per_state"] = {
            st_name: {
                **_prf(vals["tp"], vals["fp"], vals["fn"]),
                "tiles": vals["tiles"],
                "neg_tiles": vals["neg_tiles"],
                "neg_tiles_with_unmatched_preds": vals["neg_tiles_with_fp"],
            }
            for st_name, vals in sorted(per_state.items())
        }
        results[f"{conf_thresh:.2f}"] = agg

    return results
