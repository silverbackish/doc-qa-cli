import os
import json
import random
import cv2
import numpy as np

def generate_synthetic_dataset(output_dir: str, num_docs: int = 20):
    """
    Generates realistic synthetic financial document images (cheques, thermal receipts, application forms)
    along with ground-truth COCO JSON and intentionally corrupted annotator/prediction COCO JSONs.
    """
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    categories = [
        {"id": 1, "name": "amount_numeric", "supercategory": "financial_document"},
        {"id": 2, "name": "date_field", "supercategory": "financial_document"},
        {"id": 3, "name": "account_or_id_number", "supercategory": "financial_document"},
        {"id": 4, "name": "micr_code", "supercategory": "financial_document"},
        {"id": 5, "name": "tax_id", "supercategory": "financial_document"},
        {"id": 6, "name": "phone_number", "supercategory": "financial_document"},
    ]

    gt_images = []
    gt_annotations = []

    pred_images = []
    pred_annotations = []

    ann_id_counter = 1
    doc_types = ["cheque", "receipt", "invoice", "application_form"]

    for i in range(1, num_docs + 1):
        filename = f"doc_{i:03d}.jpg"
        filepath = os.path.join(images_dir, filename)

        img_h, img_w = 1000, 800
        doc_type = doc_types[(i - 1) % len(doc_types)]

        if doc_type == "receipt":
            img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 245
            for _ in range(5):
                y_line = random.randint(50, img_h - 50)
                cv2.line(img, (0, y_line), (img_w, y_line), (230, 230, 230), 1)
        elif doc_type == "cheque":
            img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 250
            cv2.rectangle(img, (20, 20), (img_w - 20, img_h - 20), (200, 220, 240), 2)
        else:
            img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

        cv2.putText(img, f"METRO {doc_type.upper()} #{i}", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 50), 2)

        fields_data = [
            {"cat_id": 1, "name": "amount_numeric", "box": [500, 300, 220, 60], "text": f"${random.randint(100, 9999)}.{random.randint(10, 99)}"},
            {"cat_id": 2, "name": "date_field", "box": [500, 150, 220, 50], "text": f"{random.randint(1,28):02d}/{random.randint(1,12):02d}/2026"},
            {"cat_id": 3, "name": "account_or_id_number", "box": [80, 300, 300, 50], "text": f"ACC-{random.randint(10000, 99999)}"},
            {"cat_id": 4, "name": "micr_code", "box": [50, 850, 700, 70], "text": f"⑆{random.randint(100000000, 999999999)}⑈ {random.randint(100,999)}⑈"},
            {"cat_id": 5, "name": "tax_id", "box": [80, 520, 250, 50], "text": f"{random.randint(10,99)}-{random.randint(1000000, 9999999)}"},
            {"cat_id": 6, "name": "phone_number", "box": [450, 520, 280, 50], "text": f"555-{random.randint(100,999)}-{random.randint(1000,9999)}"},
        ]

        cv2.imwrite(filepath, img)

        gt_images.append({
            "id": i,
            "file_name": filename,
            "width": img_w,
            "height": img_h
        })

        pred_images.append({
            "id": i,
            "file_name": filename,
            "width": img_w,
            "height": img_h
        })

        for fld in fields_data:
            bx, by, bw, bh = fld["box"]
            txt = fld["text"]

            gt_annotations.append({
                "id": ann_id_counter,
                "image_id": i,
                "category_id": fld["cat_id"],
                "bbox": [float(bx), float(by), float(bw), float(bh)],
                "area": float(bw * bh),
                "iscrowd": 0,
                "attributes": {"ground_truth_text": txt, "text": txt}
            })

            is_corrupted = (i % 4 == 0) and (fld["cat_id"] in [1, 3])

            pred_bx = bx + (random.randint(-15, 15) if is_corrupted else random.randint(-3, 3))
            pred_by = by + (random.randint(-15, 15) if is_corrupted else random.randint(-3, 3))
            pred_bw = bw + random.randint(-5, 5)
            pred_bh = bh + random.randint(-5, 5)

            pred_text = txt
            if is_corrupted:
                pred_text = txt.replace("1", "8") if "1" in txt else "INVALID_TEXT"
                det_conf = 0.52
                ocr_conf = 0.60
                regex_valid = False
            else:
                det_conf = round(random.uniform(0.85, 0.99), 2)
                ocr_conf = round(random.uniform(0.88, 0.99), 2)
                regex_valid = True

            pred_annotations.append({
                "id": ann_id_counter,
                "image_id": i,
                "category_id": fld["cat_id"],
                "bbox": [float(pred_bx), float(pred_by), float(pred_bw), float(pred_bh)],
                "area": float(pred_bw * pred_bh),
                "iscrowd": 0,
                "score": float(det_conf),
                "attributes": {
                    "predicted_text": pred_text,
                    "text": pred_text,
                    "det_confidence": float(det_conf),
                    "ocr_confidence": float(ocr_conf),
                    "regex_valid": bool(regex_valid)
                }
            })

            ann_id_counter += 1

    gt_coco = {
        "images": gt_images,
        "annotations": gt_annotations,
        "categories": categories
    }
    gt_path = os.path.join(output_dir, "gt_annotations.json")
    with open(gt_path, 'w', encoding='utf-8') as f:
        json.dump(gt_coco, f, indent=2)

    pred_coco = {
        "images": pred_images,
        "annotations": pred_annotations,
        "categories": categories
    }
    pred_path = os.path.join(output_dir, "pred_annotations.json")
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(pred_coco, f, indent=2)

    print(f"Generated {num_docs} synthetic test images and annotations in {output_dir}")
    return gt_path, pred_path

if __name__ == "__main__":
    generate_synthetic_dataset("synthetic_data", 20)
