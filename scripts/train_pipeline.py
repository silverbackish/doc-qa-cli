"""
6,000+ Image Dataset Converter & Model Fine-Tuning Pipeline (`doc-qa-kve/0.1`)

Prepares Karmyug AI Document OCR annotated bundles (`<page_id>/<page_id>.json` + image) for:
  1. YOLOv8 Layout & Visual Marks Detection (`title`, `header`, `paragraph`, `table`, `form_field`,
     `formula`, `qr`, `stamp`, `signature`, `photo`) — trainable via `ultralytics`.
  2. Multimodal VLM SFT Dataset (`sft_train.jsonl`, `sft_val.jsonl`) for fine-tuning Qwen2.5-VL / LoRA
     on multilingual OCR + table HTML + LaTeX + dynamic KVE fields at 6,000+ document scale.

Usage:
  python scripts/train_pipeline.py --bundles-dir <dir_with_doc_qa_bundles> --out-dir training_build [--train-yolo --epochs 50]
"""

import argparse
import glob
import json
import os
import random
import shutil
from typing import List, Dict

YOLO_CLASSES = [
    "title",
    "header",
    "paragraph",
    "table",
    "form_field",
    "formula",
    "qr",
    "stamp",
    "signature",
    "photo",
]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(YOLO_CLASSES)}


def export_training_datasets(bundles_dir: str, out_dir: str, val_split: float = 0.15, seed: int = 42) -> Dict[str, str]:
    json_files = sorted(glob.glob(os.path.join(bundles_dir, "**", "*.json"), recursive=True))
    valid_bundles = []
    for jf in json_files:
        try:
            data = json.load(open(jf, "r", encoding="utf-8"))
            if data.get("schema") == "doc-qa-kve/0.1":
                img_path = os.path.join(os.path.dirname(jf), data["image"]["file"])
                if os.path.exists(img_path):
                    valid_bundles.append((jf, img_path, data))
        except Exception:
            continue

    if not valid_bundles:
        raise RuntimeError(f"No valid doc-qa-kve/0.1 bundles found in {bundles_dir}")

    rng = random.Random(seed)
    rng.shuffle(valid_bundles)
    n_val = max(1, int(round(len(valid_bundles) * val_split))) if len(valid_bundles) > 2 else 1
    val_set = valid_bundles[:n_val]
    train_set = valid_bundles[n_val:] or valid_bundles

    yolo_root = os.path.join(out_dir, "yolo_layout_marks")
    sft_root = os.path.join(out_dir, "vlm_sft")
    os.makedirs(sft_root, exist_ok=True)

    for split_name, items in [("train", train_set), ("val", val_set)]:
        img_dir = os.path.join(yolo_root, "images", split_name)
        lbl_dir = os.path.join(yolo_root, "labels", split_name)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        sft_path = os.path.join(sft_root, f"sft_{split_name}.jsonl")
        with open(sft_path, "w", encoding="utf-8") as sft_f:
            for jf, img_path, data in items:
                page_id = data["page_id"]
                ext = os.path.splitext(img_path)[1]
                dst_img = os.path.join(img_dir, f"{page_id}{ext}")
                shutil.copy2(img_path, dst_img)

                w_img = max(1.0, float(data["image"]["width"]))
                h_img = max(1.0, float(data["image"]["height"]))

                yolo_lines: List[str] = []
                for reg in data.get("regions", []):
                    rtype = reg.get("type")
                    if rtype in CLASS_TO_ID and len(reg.get("poly", [])) == 4:
                        yolo_lines.append(_poly_to_yolo_line(CLASS_TO_ID[rtype], reg["poly"], w_img, h_img))

                with open(os.path.join(lbl_dir, f"{page_id}.txt"), "w", encoding="utf-8") as lf:
                    lf.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

                # Write VLM instruction-tuning record
                sft_record = {
                    "id": page_id,
                    "image": os.path.abspath(dst_img),
                    "conversations": [
                        {
                            "role": "user",
                            "content": "<image>\nExtract full doc-qa-kve/0.1 structured metadata, lines, tables, formulas, and key-value fields.",
                        },
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "meta": data["meta"],
                                    "lines": [{"id": l["id"], "text": l["text"], "script": l["script"], "mode": l["mode"]} for l in data.get("lines", [])],
                                    "tables": data.get("tables", []),
                                    "fields": data.get("fields", []),
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                }
                sft_f.write(json.dumps(sft_record, ensure_ascii=False) + "\n")

    yaml_path = os.path.join(yolo_root, "dataset.yaml")
    yaml_content = (
        f"path: {os.path.abspath(yolo_root).replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(YOLO_CLASSES)}\n"
        f"names: {YOLO_CLASSES}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)

    return {
        "yolo_yaml": yaml_path,
        "sft_train": os.path.join(sft_root, "sft_train.jsonl"),
        "sft_val": os.path.join(sft_root, "sft_val.jsonl"),
        "total_bundles": str(len(valid_bundles)),
    }


def _poly_to_yolo_line(cls_id: int, poly: List[List[float]], w_img: float, h_img: float) -> str:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x1, x2 = max(0.0, min(xs)), min(w_img, max(xs))
    y1, y2 = max(0.0, min(ys)), min(h_img, max(ys))
    cx = ((x1 + x2) / 2.0) / w_img
    cy = ((y1 + y2) / 2.0) / h_img
    bw = max(0.001, (x2 - x1) / w_img)
    bh = max(0.001, (y2 - y1) / h_img)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    parser = argparse.ArgumentParser(description="Prepare & train YOLOv8 + VLM SFT datasets from doc-qa-kve/0.1 bundles.")
    parser.add_argument("--bundles-dir", required=True, help="Directory containing doc-qa-kve/0.1 page bundles.")
    parser.add_argument("--out-dir", default="training_build", help="Output folder for YOLO and VLM SFT datasets.")
    parser.add_argument("--train-yolo", action="store_true", help="Launch YOLOv8 layout/marks training immediately.")
    parser.add_argument("--epochs", type=int, default=50, help="YOLOv8 training epochs.")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Base YOLO checkpoint.")
    args = parser.parse_args()

    summary = export_training_datasets(args.bundles_dir, args.out_dir)
    print(f"Exported {summary['total_bundles']} bundles:")
    print(f"  YOLO dataset YAML : {summary['yolo_yaml']}")
    print(f"  VLM SFT Train     : {summary['sft_train']}")
    print(f"  VLM SFT Val       : {summary['sft_val']}")

    if args.train_yolo:
        from ultralytics import YOLO
        model = YOLO(args.base_model)
        model.train(data=summary["yolo_yaml"], epochs=args.epochs, imgsz=1024, project=args.out_dir, name="yolov8_doc_qa_layout")


if __name__ == "__main__":
    main()
