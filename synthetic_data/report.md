# 📑 Quantitative Document QA Audit Report

## 📊 Executive Summary

This report provides an automated quantitative quality-assurance (QA) audit on real-world numerical documents (bank cheques, thermal receipts, invoices, and application forms).

| Metric | Value | Status / Benchmark |
| :--- | :--- | :--- |
| **Total Documents Audited** | `20` | Complete Batch |
| **Total Fields Extracted** | `120` | All Categories |
| **Passed Quality Gate** | `110 (91.7%)` | 🎯 Target > 85% |
| **Needs Human Review** | `3` | Routing Queue |
| **Flagged Anomalies / Jitter** | `7` | Review Required |
| **Mean Bounding Box IoU** | `0.8845` | 🎯 Target > 0.65 |
| **Mean Digit CER** | `0.0913` | 🎯 Target < 0.10 |
| **Batch Rejection Rate** | `8.3%` | Threshold Filter |
| **Straight-Lining Detected** | `False` | Batch Uniformity Check |

---

## 🔍 Detailed Field Breakdown & Error Analysis

- **Precision:** `91.67%`
- **Recall:** `94.17%`
- **Batch Rejection Rate:** `8.33%`
- **Flagged Image IDs:** `4, 8, 12, 16, 20`

### 🚨 Flagged Images & Failure Reasons

| Image ID | File Name | Field Name | Status | Failure Reasons | IoU | CER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4 | doc_004.jpg | amount_numeric | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.83 > 0.20) | 0.83 | 1.83 |
| 4 | doc_004.jpg | account_or_id_number | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.25 > 0.20) | 0.51 | 1.25 |
| 8 | doc_008.jpg | amount_numeric | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.83 > 0.20) | 0.61 | 1.83 |
| 8 | doc_008.jpg | account_or_id_number | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.25 > 0.20) | 0.61 | 1.25 |
| 12 | doc_012.jpg | amount_numeric | **needs_human_review** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation | 0.64 | 0.17 |
| 12 | doc_012.jpg | account_or_id_number | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.25 > 0.20) | 0.57 | 1.25 |
| 16 | doc_016.jpg | amount_numeric | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.83 > 0.20) | 0.63 | 1.83 |
| 16 | doc_016.jpg | account_or_id_number | **flagged** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation; High digit character error rate (CER 1.25 > 0.20) | 0.58 | 1.25 |
| 20 | doc_020.jpg | amount_numeric | **needs_human_review** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation | 0.59 | 0.17 |
| 20 | doc_020.jpg | account_or_id_number | **needs_human_review** | Low detection confidence (0.52 < 0.65); Low OCR confidence (0.60 < 0.75); Failed domain regex validation | 0.71 | 0.12 |

---

## 📌 Recommendations & Next Steps
1. **Human-in-the-Loop Queue:** Route items in `needs_human_review.jsonl` to annotators for manual correction of low-confidence fields.
2. **Bounding Box Calibration:** Address loose bounding boxes (IoU between 0.30 and 0.65) to prevent cropping leading or trailing digits.
3. **Digit-Swap Checks:** Double-check fields flagged with high Character Error Rate (CER > 0.20) for single-digit transposition errors (e.g. `1080` vs `1800`).
