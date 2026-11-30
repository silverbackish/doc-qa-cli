import json
import os


def generate_markdown_report(audit_dir: str, output_path: str) -> str:
    """
    Generates a Karmyug AI Vendor Rubric compliant Markdown QA report from `audit_summary.json`
    and `qa_records.json` (`doc-qa-kve/0.1` pipeline).
    """
    summary_path = os.path.join(audit_dir, "audit_summary.json")
    records_path = os.path.join(audit_dir, "qa_records.json")

    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    records = []
    if os.path.exists(records_path):
        with open(records_path, "r", encoding="utf-8") as f:
            records = json.load(f)

    total_pages = summary.get("total_pages", 0)
    accepted = summary.get("accepted_pages", 0)
    rework = summary.get("rework_pages", 0)
    rejected = summary.get("rejected_pages", 0)
    acc_rate = summary.get("acceptance_rate", 0.0)
    gate_ok = summary.get("batch_passed_95_gate", False)
    pii_leaks = summary.get("zero_tolerance_pii_violations", 0)
    reclassified = summary.get("reclassified_documents", 0)
    total_lines = summary.get("total_lines_evaluated", 0)
    total_words = summary.get("total_words_evaluated", 0)
    total_fields = summary.get("total_fields_evaluated", 0)
    line_iou = summary.get("mean_line_iou", 0.0)
    word_iou = summary.get("mean_word_iou", 0.0)
    line_prec = summary.get("mean_line_precision", 0.0)
    line_rec = summary.get("mean_line_recall", 0.0)
    cer = summary.get("mean_cer", 0.0)
    wer = summary.get("mean_wer", 0.0)
    field_f1 = summary.get("mean_field_f1", 0.0)

    gate_badge = "PASS (>=95% & 0 PII Leaks)" if gate_ok else "NEEDS REWORK / REVIEW"

    md = f"""# Karmyug AI Document Annotation & Advanced PII QA Report (`doc-qa-kve/0.1`)

## Executive Summary

| Metric | Value | Karmyug AI Rubric Target |
| :--- | :--- | :--- |
| **Total Pages Audited** | `{total_pages}` | Full Batch Automated Gate |
| **Batch Acceptance Gate** | **{gate_badge}** | >= 95.0% Accept & 0 Zero-Tolerance Faults |
| **Accepted Pages (`Accept`)** | `{accepted} ({acc_rate * 100:.1f}%)` | Target >= 95.0% |
| **Rework Queue (`Rework`)** | `{rework}` | Routed to `needs_human_review.jsonl` |
| **Rejected Pages (`Reject`)** | `{rejected}` | Excluded / Schema or PII Fault |
| **Zero-Tolerance PII Leaks** | `{pii_leaks}` | Must be `0` |
| **Customer Labels Re-Generalized** | `{reclassified}` | Tracked in `file_mapping.csv` |
| **Total Lines / Words / KV Fields** | `{total_lines}` / `{total_words}` / `{total_fields}` | 4-Point Polygon + KVE Spec |
| **Mean 4-Pt Polygon Line IoU** | `{line_iou:.4f}` | Target >= 0.70 |
| **Mean 4-Pt Polygon Word IoU** | `{word_iou:.4f}` | Target >= 0.60 |
| **Line Precision / Recall** | `{line_prec * 100:.1f}%` / `{line_rec * 100:.1f}%` | 1-to-1 Hungarian Matching |
| **Mean Unicode CER / WER** | `{cer:.4f}` / `{wer:.4f}` | Target CER < 0.05 |
| **Key-Value Field F1** | `{field_f1:.4f}` | Dynamic Domain KVE |

---

## Per-Page Audit Breakdown

| Page ID | Verified `doc_type` | Outcome | Schema OK | PII Clean | Line IoU | CER | Field F1 | Notes / Failure Reasons |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

    if records:
        for r in records:
            liou_s = f"{r['line_iou']:.3f}" if r.get("line_iou") is not None else "N/A"
            cer_s = f"{r['cer']:.3f}" if r.get("cer") is not None else "N/A"
            ff1_s = f"{r['field_f1']:.3f}" if r.get("field_f1") is not None else "N/A"
            notes = "; ".join(r.get("failure_reasons", []) + r.get("minor_notes", [])) or "Clean"
            pii_ok = "No" if r.get("zero_tolerance_pii_leak") else "Yes"
            md += (
                f"| `{r.get('page_id')}` | `{r.get('doc_type')}` | **{r.get('outcome')}** "
                f"| {r.get('schema_valid')} | {pii_ok} | {liou_s} | {cer_s} | {ff1_s} | {notes} |\n"
            )
    else:
        md += "| *No records* | - | - | - | - | - | - | - | - |\n"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md)

    return output_path
