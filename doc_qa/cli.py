import json
import os
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .extractor import DocumentExtractor
from .compiler import (
    save_page_bundle,
    write_manifest_csv,
    write_file_mapping_csv,
    export_coco_json,
    export_pascal_voc_xml,
)
from .pii import redact_document
from .qa_audit import QAAuditor
from .visualize import visualize_annotations
from .report import generate_markdown_report

app = typer.Typer(
    help="Karmyug AI compliant Multilingual Document Annotation, Auto-Generalization & Advanced PII CLI (`doc-qa-kve/0.1`)."
)
console = Console()


@app.command("prelabel")
def prelabel(
    input_dir: str = typer.Option(..., "--input", help="Directory containing customer-uploaded document images."),
    out_dir: str = typer.Option(..., "--out", help="Root output directory (emits parallel `unredacted/` and `redacted_delivery/` folders)."),
    conf_thresh: float = typer.Option(0.45, "--conf-thresh", help="Minimum confidence threshold for OCR detection."),
    backend: str = typer.Option("auto", "--backend", help="Extraction backend: `auto`, `gemini`, or `local`."),
    langs: str = typer.Option("auto", "--langs", help="OCR language codes (`auto` probes multi-script models automatically, or pass e.g. `hi,mr,en`)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Gemini API key (or set GEMINI_API_KEY env var)."),
    vlm_model: str = typer.Option("gemini-2.5-flash", "--vlm-model", help="Multimodal VLM model name when using `gemini` backend."),
    yolo_weights: Optional[str] = typer.Option(None, "--yolo-weights", help="Optional path to fine-tuned YOLOv8 layout/marks checkpoint."),
    redact_photos: bool = typer.Option(False, "--redact-photos/--no-redact-photos", help="Mask biometric ID/passport `photo` polygons in delivery output."),
    redact_signatures: bool = typer.Option(False, "--redact-signatures/--no-redact-signatures", help="Mask handwritten `signature` polygons in delivery output."),
    keep_unredacted: bool = typer.Option(False, "--keep-unredacted/--no-keep-unredacted", help="Optionally save a separate raw `unredacted/` copy alongside `redacted_delivery/`."),
    gpu: bool = typer.Option(False, "--gpu/--no-gpu", help="Enable CUDA GPU acceleration for local OCR/YOLO."),
):
    """
    Processes raw document images into `doc-qa-kve/0.1` 3-file bundles (`<id>.json`, `<id>.md`, `<id>_overlay.png`),
    verifying/overriding unreliable customer labels and outputting two parallel folders:
      1. `<out>/unredacted/` (internal verification bundle + `manifest.csv`)
      2. `<out>/redacted_delivery/` (Zero-Tolerance Advanced PII redacted bundle + `manifest.csv` + `pii_audit_log.jsonl`)
    plus `<out>/file_mapping.csv`, `<out>/needs_human_review.jsonl`, and `<out>/report.md`.
    """
    console.print(Panel.fit(
        f"[bold cyan]doc-qa prelabel (doc-qa-kve/0.1 + Auto-Generalizer + Dual-Folder Advanced PII)[/bold cyan]\n"
        f"Input: {input_dir} | Out: {out_dir} | Backend: {backend} | Langs: {langs}\n"
        f"Redact Photos: {redact_photos} | Redact Signatures: {redact_signatures}",
        border_style="cyan",
    ))

    if not os.path.exists(input_dir):
        console.print(f"[bold red]Error: Input directory {input_dir} does not exist.[/bold red]")
        raise typer.Exit(1)

    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")
    image_files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions))
    if not image_files:
        console.print(f"[bold yellow]Warning: No supported image files found in {input_dir}.[/bold yellow]")
        return

    unredacted_dir = os.path.join(out_dir, "unredacted")
    redacted_dir = os.path.join(out_dir, "redacted_delivery")
    if keep_unredacted:
        os.makedirs(unredacted_dir, exist_ok=True)
    os.makedirs(redacted_dir, exist_ok=True)

    lang_list = [x.strip() for x in langs.split(",") if x.strip()]
    extractor = DocumentExtractor(
        conf_thresh=conf_thresh,
        backend=backend,
        langs=lang_list,
        api_key=api_key,
        vlm_model=vlm_model,
        yolo_weights=yolo_weights,
        gpu=gpu,
    )
    auditor = QAAuditor(check_pii_zero_tolerance=True)

    unredacted_docs = []
    redacted_docs = []
    mappings = []
    pii_logs = []
    qa_records = []
    review_queue = []

    total_lines = 0
    total_words = 0
    total_fields = 0

    for idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(input_dir, filename)
        ext = os.path.splitext(filename)[1].lower() or ".jpg"
        console.print(f"[{idx}/{len(image_files)}] Processing [bold]{filename}[/bold]...")

        try:
            doc, orig_img, mapping = extractor.extract_page(img_path, seq_index=idx)

            # 1. Optionally save raw unredacted copy only when `--keep-unredacted` is requested
            if keep_unredacted:
                save_page_bundle(doc, orig_img, unredacted_dir, image_ext=ext)
                unredacted_docs.append(doc)
            mappings.append(mapping)

            # 2. Run Advanced PII Redaction & Save Parallel `redacted_delivery/` Bundle
            red_doc, red_img, page_pii_logs = redact_document(
                doc,
                orig_img,
                redact_photos=redact_photos,
                redact_signatures=redact_signatures,
            )
            save_page_bundle(red_doc, red_img, redacted_dir, image_ext=ext)
            redacted_docs.append(red_doc)
            pii_logs.extend(page_pii_logs)

            # 3. Run Zero-Tolerance Self-Audit on the Delivery Bundle
            qa_rec = auditor.audit_page(
                red_doc,
                gt_doc=None,
                was_reclassified=mapping.was_reclassified,
                enforce_pii_redacted=True,
            )
            qa_records.append(qa_rec)

            total_lines += len(doc.lines)
            total_words += sum(len(l.words) for l in doc.lines)
            total_fields += len(doc.fields)

            if qa_rec.outcome in ("Rework", "Reject") or mapping.confidence < 0.60:
                review_queue.append({
                    "page_id": doc.page_id,
                    "original_file": filename,
                    "verified_doc_type": doc.meta.doc_type,
                    "outcome": qa_rec.outcome,
                    "confidence": round(mapping.confidence, 3),
                    "reasons": qa_rec.failure_reasons or ["Low classification confidence"],
                })

            reclass_tag = "[yellow](re-generalized)[/yellow]" if mapping.was_reclassified else "[green](hint verified)[/green]"
            console.print(
                f"   -> [cyan]{doc.page_id}[/cyan] {reclass_tag} | langs={doc.meta.languages} "
                f"| lines={len(doc.lines)} | fields={len(doc.fields)} | PII masked={len(page_pii_logs)} | QA={qa_rec.outcome}"
            )
        except Exception as e:
            console.print(f"[bold red]Error processing {filename}: {e}[/bold red]")

    # Write batch manifests, file_mapping.csv, COCO JSON, Pascal VOC XML, PII audit log, review queue, and QA summary
    if keep_unredacted:
        write_manifest_csv(unredacted_docs, os.path.join(unredacted_dir, "manifest.csv"))
        export_coco_json(unredacted_docs, os.path.join(unredacted_dir, "coco_annotations.json"))
        export_pascal_voc_xml(unredacted_docs, os.path.join(unredacted_dir, "voc"))
    write_manifest_csv(redacted_docs, os.path.join(redacted_dir, "manifest.csv"))
    coco_out_path = os.path.join(redacted_dir, "coco_annotations.json")
    voc_out_dir = os.path.join(redacted_dir, "voc")
    export_coco_json(redacted_docs, coco_out_path)
    export_pascal_voc_xml(redacted_docs, voc_out_dir)
    mapping_csv_path = write_file_mapping_csv(mappings, os.path.join(out_dir, "file_mapping.csv"))

    pii_log_path = os.path.join(redacted_dir, "pii_audit_log.jsonl")
    with open(pii_log_path, "w", encoding="utf-8") as f:
        for rec in pii_logs:
            f.write(json.dumps(rec.model_dump(), ensure_ascii=False) + "\n")

    review_path = os.path.join(out_dir, "needs_human_review.jsonl")
    with open(review_path, "w", encoding="utf-8") as f:
        for item in review_queue:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = auditor.summarize_records(
        qa_records,
        total_lines=total_lines,
        total_words=total_words,
        total_fields=total_fields,
    )
    with open(os.path.join(out_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary.model_dump(), f, indent=2)
    with open(os.path.join(out_dir, "qa_records.json"), "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in qa_records], f, indent=2)

    report_path = generate_markdown_report(out_dir, os.path.join(out_dir, "report.md"))

    console.print("\n[bold green]Batch processing complete![/bold green]")
    if keep_unredacted:
        console.print(f"  0. Unredacted backup  : [cyan]{unredacted_dir}[/cyan]")
    console.print(f"  1. Redacted delivery  : [cyan]{redacted_dir}[/cyan] ({len(pii_logs)} PII spans masked, {summary.zero_tolerance_pii_violations} leaks)")
    console.print(f"  2. File mapping table : [cyan]{mapping_csv_path}[/cyan] ({summary.reclassified_documents} re-generalized)")
    console.print(f"  3. QA Rubric Report   : [cyan]{report_path}[/cyan]")


@app.command("visualize")
def visualize(
    input_dir: str = typer.Option(..., "--input", help="Directory containing source images or page bundles."),
    bundles: str = typer.Option(..., "--bundles", help="Path to `doc-qa-kve/0.1` bundle directory or single JSON file."),
    out: str = typer.Option(..., "--out", help="Output directory for 5-color visual overlays."),
):
    """Renders 5-color `doc-qa-kve/0.1` verification overlays (`<page_id>_overlay.png`)."""
    if not os.path.exists(bundles):
        console.print(f"[bold red]Error: Bundles path {bundles} not found.[/bold red]")
        raise typer.Exit(1)
    rendered_dir = visualize_annotations(input_dir, bundles, out)
    console.print(f"[bold green]5-color overlays rendered in [cyan]{rendered_dir}[/cyan][/bold green]")


@app.command("audit")
def audit(
    pred: str = typer.Option(..., "--pred", help="Directory (or JSON) of predicted `doc-qa-kve/0.1` bundles."),
    gt: Optional[str] = typer.Option(None, "--gt", help="Optional directory (or JSON) of gold ground-truth bundles."),
    iou_thresh: float = typer.Option(0.5, "--iou-thresh", help="4-point polygon IoU threshold for 1-to-1 matching."),
    check_pii: bool = typer.Option(False, "--check-pii/--no-check-pii", help="Enforce Zero-Tolerance PII leak verification."),
):
    """
    Runs 1-to-1 Hungarian 4-point polygon matching, Unicode CER/WER, KVE Field F1, and Zero-Tolerance PII audit.
    """
    if not os.path.exists(pred):
        console.print(f"[bold red]Error: Prediction path {pred} not found.[/bold red]")
        raise typer.Exit(1)

    auditor = QAAuditor(iou_thresh=iou_thresh, check_pii_zero_tolerance=check_pii)
    records, summary = auditor.audit_bundles(pred, gt)

    table = Table(title="Karmyug AI (`doc-qa-kve/0.1`) QA & PII Audit Summary")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")

    table.add_row("Total Pages Evaluated", str(summary.total_pages))
    table.add_row("Accepted (`Accept`)", f"{summary.accepted_pages} ({summary.acceptance_rate * 100:.1f}%)")
    table.add_row("Rework / Reject", f"{summary.rework_pages} / {summary.rejected_pages}")
    table.add_row("Karmyug >=95% Gate", "PASS" if summary.batch_passed_95_gate else "FAIL / REWORK")
    table.add_row("Zero-Tolerance PII Leaks", str(summary.zero_tolerance_pii_violations))
    if gt:
        table.add_row("Mean 4-Pt Line IoU", f"{summary.mean_line_iou:.4f}")
        table.add_row("Line Precision / Recall", f"{summary.mean_line_precision * 100:.1f}% / {summary.mean_line_recall * 100:.1f}%")
        table.add_row("Mean Unicode CER / WER", f"{summary.mean_cer:.4f} / {summary.mean_wer:.4f}")
        table.add_row("Mean Key-Value Field F1", f"{summary.mean_field_f1:.4f}")

    console.print(table)

    out_dir = pred if os.path.isdir(pred) else (os.path.dirname(pred) or ".")
    with open(os.path.join(out_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary.model_dump(), f, indent=2)
    with open(os.path.join(out_dir, "qa_records.json"), "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in records], f, indent=2)


@app.command("report")
def report(
    audit_dir: str = typer.Option(..., "--audit-dir", help="Directory containing `audit_summary.json` and `qa_records.json`."),
    out: str = typer.Option("report.md", "--out", help="Output path for Markdown QA report."),
):
    """Generates a quantitative Karmyug AI Rubric Markdown QA summary report."""
    report_path = generate_markdown_report(audit_dir, out)
    console.print(f"[bold green]Markdown report generated at [cyan]{report_path}[/cyan][/bold green]")


@app.command("export")
def export_formats(
    bundles: str = typer.Option(..., "--bundles", help="Directory containing `doc-qa-kve/0.1` page bundles."),
    coco_out: Optional[str] = typer.Option(None, "--coco-out", help="Output path for COCO JSON (defaults to `<bundles>/coco_annotations.json`)."),
    voc_dir: Optional[str] = typer.Option(None, "--voc-dir", help="Output directory for Pascal VOC XMLs (defaults to `<bundles>/voc`)."),
):
    """Exports `doc-qa-kve/0.1` bundles to standard COCO JSON (`coco_annotations.json`) and Pascal VOC XML (`voc/<page_id>.xml`)."""
    c_path = coco_out or os.path.join(bundles, "coco_annotations.json")
    v_dir = voc_dir or os.path.join(bundles, "voc")
    coco_data = export_coco_json(bundles, c_path)
    xml_files = export_pascal_voc_xml(bundles, v_dir)
    console.print(
        f"[bold green]Exported COCO JSON ({len(coco_data['images'])} images, {len(coco_data['annotations'])} annotations) -> [cyan]{c_path}[/cyan][/bold green]"
    )
    console.print(
        f"[bold green]Exported Pascal VOC XML ({len(xml_files)} files) -> [cyan]{v_dir}[/cyan][/bold green]"
    )


if __name__ == "__main__":
    app()
