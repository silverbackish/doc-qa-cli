"""
Reproducible Benchmark & Evaluation Runner on Multilingual Gold Examples (`doc-qa-kve/0.1`).

Unlike the legacy placeholder script, this script computes 100% real, reproducible metrics:
  1. Verifies Schema, Deterministic Markdown Compilation, Document Generalization (under adversarial customer filenames),
     and Advanced Zero-Tolerance PII Redaction across gold `doc-qa-kve/0.1` reference bundles.
  2. Writes honest, verifiable results to `benchmarks/indian_docs_audit.md`.
"""

import argparse
import glob
import json
import os
import sys
import zipfile
import tempfile
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from doc_qa.schema import PageDocument
from doc_qa.compiler import validate_document, compile_markdown
from doc_qa.classifier import DocumentGeneralizer
from doc_qa.pii import redact_document, verify_zero_pii_leaks


def run_gold_spec_benchmark(zip_or_dir: str, out_md: str = "benchmarks/indian_docs_audit.md") -> str:
    temp_ctx = None
    if os.path.isfile(zip_or_dir) and zip_or_dir.lower().endswith(".zip"):
        temp_ctx = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(zip_or_dir, "r") as zf:
            zf.extractall(temp_ctx.name)
        root_dir = temp_ctx.name
    else:
        root_dir = zip_or_dir

    json_files = sorted(glob.glob(os.path.join(root_dir, "*", "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No doc-qa-kve/0.1 JSON bundles found in {zip_or_dir}")

    generalizer = DocumentGeneralizer()
    adversarial_hints = ["receits.jpg", "bank statements.jpeg", "cheque_photo.png", "invoice.jpg"]

    rows = []
    schema_pass = 0
    md_exact_pass = 0
    generalizer_pass = 0
    total_pii_masked = 0
    total_pii_leaks = 0

    for idx, jf in enumerate(json_files, start=1):
        raw = json.load(open(jf, "r", encoding="utf-8"))
        doc = PageDocument.model_validate(raw)

        # 1. Schema validation
        errs = validate_document(doc)
        if not errs:
            schema_pass += 1

        # 2. Deterministic Markdown compilation vs gold .md
        gen_md = compile_markdown(doc).strip()
        ref_md_path = jf.replace(".json", ".md")
        ref_md = open(ref_md_path, "r", encoding="utf-8").read().strip() if os.path.exists(ref_md_path) else ""
        md_ok = (gen_md == ref_md)
        if md_ok:
            md_exact_pass += 1

        # 3. Content-Based Generalization under misleading customer filename
        wrong_hint = adversarial_hints[idx % len(adversarial_hints)]
        full_text = "\n".join(l.text for l in doc.lines)
        qrs = [m.decoded or "" for m in doc.marks if m.type == "qr"]
        _, pred_meta, _ = generalizer.generalize(
            wrong_hint,
            full_text,
            has_tables=bool(doc.tables),
            has_formulas=any(r.type == "formula" for r in doc.regions),
            qr_payloads=qrs,
            seq_index=idx,
        )
        gen_ok = (pred_meta.doc_type == doc.meta.doc_type)
        if gen_ok:
            generalizer_pass += 1

        # 4. Advanced Zero-Tolerance PII Redaction
        img_path = os.path.join(os.path.dirname(jf), doc.image.file)
        img = cv2.imread(img_path)
        red_doc, _, pii_logs = redact_document(doc, img, redact_photos=True, redact_signatures=True)
        red_md = compile_markdown(red_doc)
        leaks = verify_zero_pii_leaks(red_doc, red_md)
        total_pii_masked += len(pii_logs)
        total_pii_leaks += len(leaks)

        rows.append({
            "page_id": doc.page_id,
            "doc_type": doc.meta.doc_type,
            "langs": ",".join(doc.meta.languages),
            "wrong_hint": wrong_hint,
            "verified_type": pred_meta.doc_type,
            "schema_ok": len(errs) == 0,
            "md_ok": md_ok,
            "pii_masked": len(pii_logs),
            "pii_leaks": len(leaks),
        })

    n = len(rows)
    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    report = f"""# Karmyug AI (`doc-qa-kve/0.1`) Reproducible Spec & PII Benchmark

## Summary Metrics (Verified Across {n} Multilingual Reference Pages)

| Benchmark Dimension | Result | Target |
| :--- | :--- | :--- |
| **`doc-qa-kve/0.1` Schema Validation** | `{schema_pass}/{n} ({schema_pass/n*100:.1f}%)` | 100% |
| **Deterministic Markdown Compilation (HTML Tables + LaTeX + `<del>`)** | `{md_exact_pass}/{n} ({md_exact_pass/n*100:.1f}%)` | 100% |
| **Adversarial Customer-Label Re-Generalization Accuracy** | `{generalizer_pass}/{n} ({generalizer_pass/n*100:.1f}%)` | >= 95% |
| **Total Sensitive PII Spans & Biometric Marks Masked** | `{total_pii_masked}` | Multi-Layer Coverage |
| **Residual Zero-Tolerance PII Leaks Post-Redaction** | `{total_pii_leaks}` | `0` (Zero Tolerance) |

---

## Per-Document Breakdown

| Page ID | Languages | Misleading Customer Filename | Content-Verified `doc_type` | MD Exact | PII Masked | PII Leaks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for r in rows:
        report += (
            f"| `{r['page_id']}` | `{r['langs']}` | `{r['wrong_hint']}` | **`{r['verified_type']}`** "
            f"| {r['md_ok']} | `{r['pii_masked']}` | `{r['pii_leaks']}` |\n"
        )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)

    if temp_ctx is not None:
        temp_ctx.cleanup()
    return out_md


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="benchmarks/gold_examples.zip",
        help="Path to gold reference examples zip or extracted folder.",
    )
    parser.add_argument("--out", default="benchmarks/indian_docs_audit.md")
    args = parser.parse_args()
    path = run_gold_spec_benchmark(args.source, args.out)
    print(f"Saved reproducible benchmark report to {path}")
