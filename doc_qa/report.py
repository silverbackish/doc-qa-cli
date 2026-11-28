import os
import json

def generate_markdown_report(audit_dir: str, output_path: str) -> str:
    """
    Generates a quantitative Markdown QA summary with exact numbers:
    precision, recall, CER, rejection rate, and flagged image IDs.
    """
    summary_path = os.path.join(audit_dir, "audit_summary.json")
    records_path = os.path.join(audit_dir, "qa_records.json")

    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)

    records = []
    if os.path.exists(records_path):
        with open(records_path, 'r', encoding='utf-8') as f:
            records = json.load(f)

    total_docs = summary.get("total_images", 0)
    total_fields = summary.get("total_fields", 0)
    passed = summary.get("passed_count", 0)
    needs_review = summary.get("needs_review_count", 0)
    flagged = summary.get("flagged_count", 0)
    mean_iou = summary.get("mean_iou", 0.0)
    mean_cer = summary.get("mean_cer", 0.0)
    precision = summary.get("precision", 0.0)
    recall = summary.get("recall", 0.0)
    rejection_rate = summary.get("rejection_rate", 0.0)
    flagged_ids = summary.get("flagged_image_ids", [])
    anomaly_details = summary.get("anomaly_details", {})

    md_content = f"""# 📑 Quantitative Document QA Audit Report

## 📊 Executive Summary

This report provides an automated quantitative quality-assurance (QA) audit on real-world numerical documents (bank cheques, thermal receipts, invoices, and application forms).

| Metric | Value | Status / Benchmark |
| :--- | :--- | :--- |
| **Total Documents Audited** | `{total_docs}` | Complete Batch |
| **Total Fields Extracted** | `{total_fields}` | All Categories |
| **Passed Quality Gate** | `{passed} ({precision * 100:.1f}%)` | 🎯 Target > 85% |
| **Needs Human Review** | `{needs_review}` | Routing Queue |
| **Flagged Anomalies / Jitter** | `{flagged}` | Review Required |
| **Mean Bounding Box IoU** | `{mean_iou:.4f}` | 🎯 Target > 0.65 |
| **Mean Digit CER** | `{mean_cer:.4f}` | 🎯 Target < 0.10 |
| **Batch Rejection Rate** | `{rejection_rate * 100:.1f}%` | Threshold Filter |
| **Straight-Lining Detected** | `{anomaly_details.get('straight_lining_detected', False)}` | Batch Uniformity Check |

---

## 🔍 Detailed Field Breakdown & Error Analysis

- **Precision:** `{precision * 100:.2f}%`
- **Recall:** `{recall * 100:.2f}%`
- **Batch Rejection Rate:** `{rejection_rate * 100:.2f}%`
- **Flagged Image IDs:** `{', '.join(map(str, flagged_ids)) if flagged_ids else 'None'}`

### 🚨 Flagged Images & Failure Reasons
"""

    flagged_records = [r for r in records if r.get("status") in ["flagged", "needs_human_review"]]
    if flagged_records:
        md_content += "\n| Image ID | File Name | Field Name | Status | Failure Reasons | IoU | CER |\n"
        md_content += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        for r in flagged_records[:25]: # limit table size
            reasons = "; ".join(r.get("failure_reasons", ["Review needed"]))
            md_content += f"| {r.get('image_id')} | {r.get('file_name')} | {r.get('field_name')} | **{r.get('status')}** | {reasons} | {r.get('iou', 0):.2f} | {r.get('cer', 0):.2f} |\n"
    else:
        md_content += "\n*No anomalous or flagged images detected in this batch.*\n"

    md_content += """
---

## 📌 Recommendations & Next Steps
1. **Human-in-the-Loop Queue:** Route items in `needs_human_review.jsonl` to annotators for manual correction of low-confidence fields.
2. **Bounding Box Calibration:** Address loose bounding boxes (IoU between 0.30 and 0.65) to prevent cropping leading or trailing digits.
3. **Digit-Swap Checks:** Double-check fields flagged with high Character Error Rate (CER > 0.20) for single-digit transposition errors (e.g. `1080` vs `1800`).
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(md_content)

    return output_path
