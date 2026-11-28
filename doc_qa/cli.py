import os
import json
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .extractor import DocumentExtractor
from .qa_audit import QAAuditor
from .schema import CocoDataset, CocoImage, CocoAnnotation, CocoCategory
from .report import generate_markdown_report

app = typer.Typer(help="Production-grade Python CLI tool for document pre-labeling, OCR extraction, and QA auditing.")
console = Console()

@app.command("prelabel")
def prelabel(
    input_dir: str = typer.Option(..., "--input", help="Directory containing source document images."),
    out_dir: str = typer.Option(..., "--out", help="Output directory for COCO JSON and JSONL records."),
    conf_thresh: float = typer.Option(0.65, "--conf-thresh", help="Confidence threshold for layout/field detection.")
):
    """
    Runs layout/field detection and OCR on mixed document images, outputting standardized COCO JSON + per-image JSONL records.
    """
    console.print(Panel.fit(f"[bold cyan]doc-qa prelabel[/bold cyan]\nInput: {input_dir} | Output: {out_dir} | Conf: {conf_thresh}", border_style="cyan"))

    if not os.path.exists(input_dir):
        console.print(f"[bold red]Error: Input directory {input_dir} does not exist.[/bold red]")
        raise typer.Exit(1)

    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "needs_human_review.jsonl")

    extractor = DocumentExtractor(conf_thresh=conf_thresh)

    images = []
    annotations = []
    jsonl_records = []

    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]

    if not image_files:
        console.print(f"[bold yellow]Warning: No supported image files found in {input_dir}.[/bold yellow]")
        return

    ann_id = 1
    for img_idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(input_dir, filename)
        console.print(f"Processing [bold]{filename}[/bold]...")

        try:
            fields, metadata = extractor.detect_and_extract(img_path)

            images.append({
                "id": img_idx,
                "file_name": filename,
                "width": metadata["original_width"],
                "height": metadata["original_height"]
            })

            category_mapping = {
                "amount_numeric": 1,
                "date_field": 2,
                "account_or_id_number": 3,
                "micr_code": 4,
                "tax_id": 5,
                "phone_number": 6
            }

            for field in fields:
                cat_name = field["field_name"]
                cat_id = category_mapping.get(cat_name, 1)
                bx, by, bw, bh = field["bbox"]

                annotations.append({
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": cat_id,
                    "bbox": [bx, by, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "score": field["det_confidence"],
                    "attributes": {
                        "predicted_text": field["predicted_text"],
                        "normalized_value": field["normalized_value"],
                        "det_confidence": field["det_confidence"],
                        "ocr_confidence": field["ocr_confidence"],
                        "regex_valid": field["regex_valid"]
                    }
                })

                if field["status"] == "needs_human_review":
                    record = {
                        "image_id": img_idx,
                        "file_name": filename,
                        "field_name": cat_name,
                        "predicted_text": field["predicted_text"],
                        "det_confidence": field["det_confidence"],
                        "ocr_confidence": field["ocr_confidence"],
                        "regex_valid": field["regex_valid"],
                        "status": "needs_human_review"
                    }
                    jsonl_records.append(record)

                ann_id += 1

        except Exception as e:
            console.print(f"[bold red]Error processing {filename}: {e}[/bold red]")

    # Save COCO JSON
    coco_data = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "amount_numeric", "supercategory": "financial_document"},
            {"id": 2, "name": "date_field", "supercategory": "financial_document"},
            {"id": 3, "name": "account_or_id_number", "supercategory": "financial_document"},
            {"id": 4, "name": "micr_code", "supercategory": "financial_document"},
            {"id": 5, "name": "tax_id", "supercategory": "financial_document"},
            {"id": 6, "name": "phone_number", "supercategory": "financial_document"},
        ]
    }

    coco_out_path = os.path.join(out_dir, "coco_predictions.json")
    with open(coco_out_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=2)

    # Save JSONL queue
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for rec in jsonl_records:
            f.write(json.dumps(rec) + "\n")

    console.print(f"[bold green]Pre-labeling complete![/bold green]")
    console.print(f"Saved COCO JSON: [cyan]{coco_out_path}[/cyan]")
    console.print(f"Saved Review Queue JSONL: [cyan]{jsonl_path}[/cyan] ({len(jsonl_records)} items)")

@app.command("audit")
def audit(
    pred: str = typer.Option(..., "--pred", help="Path to predicted COCO JSON."),
    gt: str = typer.Option(..., "--gt", help="Path to ground-truth COCO JSON."),
    iou_thresh: float = typer.Option(0.5, "--iou-thresh", help="IoU threshold for box matching.")
):
    """
    Compares human annotator labels against model predictions or gold-standard sets, computing IoU, CER, and flagging anomalies.
    """
    console.print(Panel.fit(f"[bold cyan]doc-qa audit[/bold cyan]\nPred: {pred} | GT: {gt} | IoU Thresh: {iou_thresh}", border_style="cyan"))

    if not os.path.exists(pred) or not os.path.exists(gt):
        console.print(f"[bold red]Error: Prediction or Ground Truth JSON file not found.[/bold red]")
        raise typer.Exit(1)

    auditor = QAAuditor(iou_thresh=iou_thresh)
    records, summary = auditor.audit_datasets(pred, gt)

    # Print Rich Summary Table
    table = Table(title="📊 Annotation QA Audit Summary")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")

    table.add_row("Total Documents", str(summary.total_images))
    table.add_row("Total Fields Evaluated", str(summary.total_fields))
    table.add_row("Passed Quality Gate", f"{summary.passed_count} ({summary.precision*100:.1f}%)")
    table.add_row("Needs Human Review", str(summary.needs_review_count))
    table.add_row("Flagged Anomalies", str(summary.flagged_count))
    table.add_row("Mean IoU", f"{summary.mean_iou:.4f}")
    table.add_row("Mean CER (Digits)", f"{summary.mean_cer:.4f}")
    table.add_row("Batch Rejection Rate", f"{summary.rejection_rate*100:.1f}%")
    table.add_row("Straight-Lining Detected", str(summary.anomaly_details.get("straight_lining_detected", False)))

    console.print(table)

    # Save audit results
    output_dir = os.path.dirname(pred) if os.path.dirname(pred) else "."
    summary_path = os.path.join(output_dir, "audit_summary.json")
    records_path = os.path.join(output_dir, "qa_records.json")

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary.dict(), f, indent=2)

    with open(records_path, 'w', encoding='utf-8') as f:
        json.dump([r.dict() for r in records], f, indent=2)

    console.print(f"[bold green]Audit complete! Summary saved to {summary_path}[/bold green]")

@app.command("report")
def report(
    audit_dir: str = typer.Option(..., "--audit-dir", help="Directory containing audit results."),
    out: str = typer.Option("report.md", "--out", help="Output path for Markdown QA report.")
):
    """
    Generates a quantitative Markdown QA summary report.
    """
    console.print(Panel.fit(f"[bold cyan]doc-qa report[/bold cyan]\nAudit Dir: {audit_dir} | Output: {out}", border_style="cyan"))

    if not os.path.exists(audit_dir):
        os.makedirs(audit_dir, exist_ok=True)

    report_path = generate_markdown_report(audit_dir, out)
    console.print(f"[bold green]Markdown report successfully generated at [cyan]{report_path}[/cyan][/bold green]")

if __name__ == "__main__":
    app()
