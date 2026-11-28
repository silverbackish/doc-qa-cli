import os
import json
import logging
from typing import List, Dict, Any, Tuple
from .schema import QARecord, BatchAuditSummary

logger = logging.getLogger("doc-qa-cli")

def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    Computes Intersection over Union (IoU) between two bounding boxes [x, y, w, h].
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)

    inter_width = max(0.0, xb - xa)
    inter_height = max(0.0, yb - ya)
    inter_area = inter_width * inter_height

    if inter_area == 0.0:
        return 0.0

    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    if union_area <= 0.0:
        return 0.0

    return float(inter_area / union_area)

def compute_cer(ref: str, hyp: str) -> float:
    """
    Computes Character Error Rate (CER) specifically on digit/character strings.
    Levenshtein distance / len(ref)
    """
    if not ref:
        return 0.0 if not hyp else 1.0

    ref_digits = ''.join(c for c in ref if c.isdigit() or c.isalnum())
    hyp_digits = ''.join(c for c in hyp if c.isdigit() or c.isalnum())

    if not ref_digits:
        return 0.0 if not hyp_digits else 1.0

    len_ref = len(ref_digits)
    len_hyp = len(hyp_digits)

    # Levenshtein distance dynamic programming matrix
    dp = [[0] * (len_hyp + 1) for _ in range(len_ref + 1)]
    for i in range(len_ref + 1):
        dp[i][0] = i
    for j in range(len_hyp + 1):
        dp[0][j] = j

    for i in range(1, len_ref + 1):
        for j in range(1, len_hyp + 1):
            cost = 0 if ref_digits[i - 1] == hyp_digits[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )

    return float(dp[len_ref][len_hyp] / len_ref)

class QAAuditor:
    def __init__(self, iou_thresh: float = 0.5):
        self.iou_thresh = iou_thresh

    def audit_datasets(self, pred_coco_path: str, gt_coco_path: str) -> Tuple[List[QARecord], BatchAuditSummary]:
        """
        Compares predicted/annotator COCO JSON against gold-standard GT COCO JSON.
        Computes IoU, CER, low-confidence routing, box jitter, and batch anomalies.
        """
        with open(pred_coco_path, 'r', encoding='utf-8') as f:
            pred_data = json.load(f)
        with open(gt_coco_path, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)

        # Index annotations by image_id and category_id
        gt_map = {}
        for ann in gt_data.get("annotations", []):
            img_id = ann["image_id"]
            cat_id = ann["category_id"]
            key = (img_id, cat_id)
            if key not in gt_map:
                gt_map[key] = []
            gt_map[key].append(ann)

        cat_id_to_name = {c["id"]: c["name"] for c in gt_data.get("categories", [])}
        img_id_to_name = {img["id"]: img["file_name"] for img in gt_data.get("images", [])}

        qa_records: List[QARecord] = []

        total_fields = 0
        passed_count = 0
        needs_review_count = 0
        flagged_count = 0

        ious = []
        cers = []
        flagged_image_ids = set()

        pred_annotations = pred_data.get("annotations", [])

        for pred_ann in pred_annotations:
            total_fields += 1
            img_id = pred_ann["image_id"]
            cat_id = pred_ann["category_id"]
            field_name = cat_id_to_name.get(cat_id, f"field_{cat_id}")
            file_name = img_id_to_name.get(img_id, f"image_{img_id}.jpg")

            pred_box = pred_ann.get("bbox", [0, 0, 0, 0])
            attrs = pred_ann.get("attributes", {})
            pred_text = attrs.get("predicted_text", attrs.get("text", ""))
            det_conf = pred_ann.get("score", attrs.get("det_confidence", 1.0))
            ocr_conf = attrs.get("ocr_confidence", 1.0)
            regex_valid = attrs.get("regex_valid", True)

            # Find matching GT annotation
            matching_gts = gt_map.get((img_id, cat_id), [])

            best_iou = 0.0
            gt_text = ""
            if matching_gts:
                # Pick GT with highest IoU
                best_gt = max(matching_gts, key=lambda g: compute_iou(pred_box, g["bbox"]))
                best_iou = compute_iou(pred_box, best_gt["bbox"])
                gt_attrs = best_gt.get("attributes", {})
                gt_text = gt_attrs.get("ground_truth_text", gt_attrs.get("text", ""))

            ious.append(best_iou)

            cer = compute_cer(gt_text, pred_text) if gt_text else 0.0
            cers.append(cer)

            failure_reasons = []
            status = "pass"

            # Quality checks
            if det_conf < 0.65:
                failure_reasons.append(f"Low detection confidence ({det_conf:.2f} < 0.65)")
            if ocr_conf < 0.75:
                failure_reasons.append(f"Low OCR confidence ({ocr_conf:.2f} < 0.75)")
            if not regex_valid:
                failure_reasons.append("Failed domain regex validation")
            if best_iou > 0.0 and best_iou < 0.30:
                failure_reasons.append(f"Severe bounding box mismatch (IoU {best_iou:.2f} < 0.30)")
            elif best_iou >= 0.30 and best_iou < self.iou_thresh:
                failure_reasons.append(f"Box jitter / loose annotation (IoU {best_iou:.2f} between 0.30 and {self.iou_thresh})")
                flagged_image_ids.add(img_id)
                flagged_count += 1
                status = "flagged"
            if cer > 0.20:
                failure_reasons.append(f"High digit character error rate (CER {cer:.2f} > 0.20)")
                flagged_image_ids.add(img_id)
                flagged_count += 1
                status = "flagged"

            if failure_reasons and status != "flagged":
                status = "needs_human_review"
                needs_review_count += 1
                flagged_image_ids.add(img_id)
            elif status == "pass":
                passed_count += 1

            record = QARecord(
                image_id=img_id,
                file_name=file_name,
                field_name=field_name,
                predicted_text=str(pred_text),
                ground_truth_text=str(gt_text) if gt_text else None,
                det_confidence=float(det_conf),
                ocr_confidence=float(ocr_conf),
                regex_valid=bool(regex_valid),
                failure_reasons=failure_reasons,
                iou=float(best_iou),
                cer=float(cer),
                status=status
            )
            qa_records.append(record)

        # Batch anomaly detection (straight-lining detection)
        box_dimensions = [tuple(ann.get("bbox", [])[2:]) for ann in pred_annotations]
        unique_dims = set(box_dimensions)
        straight_lining_detected = len(pred_annotations) > 3 and len(unique_dims) <= 1

        anomaly_details = {
            "straight_lining_detected": straight_lining_detected,
            "unique_box_dimensions_ratio": len(unique_dims) / max(1, len(pred_annotations))
        }

        mean_iou = float(sum(ious) / len(ious)) if ious else 0.0
        mean_cer = float(sum(cers) / len(cers)) if cers else 0.0
        total_images = len(pred_data.get("images", []))

        precision = float(passed_count / max(1, total_fields))
        recall = float((passed_count + needs_review_count) / max(1, total_fields))
        rejection_rate = float((needs_review_count + flagged_count) / max(1, total_fields))

        summary = BatchAuditSummary(
            total_images=total_images,
            total_fields=total_fields,
            passed_count=passed_count,
            needs_review_count=needs_review_count,
            flagged_count=flagged_count,
            mean_iou=round(mean_iou, 4),
            mean_cer=round(mean_cer, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            rejection_rate=round(rejection_rate, 4),
            flagged_image_ids=sorted(list(flagged_image_ids)),
            anomaly_details=anomaly_details
        )

        return qa_records, summary
