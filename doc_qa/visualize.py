import os
import json
import glob
import cv2
import numpy as np
from typing import Union
from .schema import PageDocument

# Sleek, minimal 5-color specification (`doc-qa-kve/0.1`):
# - Orange  = compact layout regions (thin 1px subtle frame)
# - Green   = tight text lines (1px)
# - Blue    = tight individual words (1px)
# - Magenta = key-value field values (2px + crisp micro-label)
# - Red     = visual marks: stamps, signatures, photos, QR codes (2px)
COLOR_REGION = (20, 145, 245)     # Crisp Orange
COLOR_LINE = (45, 165, 45)        # Crisp Green
COLOR_WORD = (210, 105, 20)       # Crisp Blue
COLOR_FIELD = (175, 15, 195)      # Crisp Magenta
COLOR_MARK = (25, 25, 220)        # Crisp Red


def render_overlay(
    image_or_path: Union[str, np.ndarray],
    doc: PageDocument,
    output_path: str,
) -> str:
    """
    Renders a clean, minimal, professional 5-color `doc-qa-kve/0.1` verification overlay:
      - Minimal tight word & line polygons (1px)
      - Subtle compact region frames (1px, semi-blended so it never clutters dense forms)
      - Highlighted Key-Value `fields` (Magenta + non-overlapping micro-tag)
      - Tight visual `marks` (Red)
    """
    if isinstance(image_or_path, str):
        img = cv2.imread(image_or_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image at {image_or_path}")
    else:
        img = image_or_path.copy()

    is_redacted = (getattr(doc.meta, "pii", "unredacted") == "redacted")

    def _is_redacted_text(s: str) -> bool:
        if not s:
            return False
        t = s.strip()
        return t.startswith("[PII_") or t.startswith("[REDACTED_")

    def _is_blacked_out_poly(poly) -> bool:
        if not is_redacted or not poly or len(poly) != 4:
            return False
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        h_i, w_i = img.shape[:2]
        x1, x2 = max(0, min(xs)), min(w_i, max(xs))
        y1, y2 = max(0, min(ys)), min(h_i, max(ys))
        if x2 - x1 < 3 or y2 - y1 < 3:
            return False
        roi = img[y1:y2, x1:x2]
        return float(np.mean(roi < 35)) >= 0.45

    # Track solid black PII mask regions from source image so we can re-stamp them cleanly after drawing overlays
    black_mask = np.all(img <= 20, axis=2) if (is_redacted and len(img.shape) == 3) else (img <= 20 if is_redacted else None)

    # 1. Subtle 55%-opacity Orange region outlines (keeps layout clear without big heavy boxes)
    region_layer = img.copy()
    for reg in doc.regions:
        if reg.type in ("qr", "stamp", "signature", "photo"):
            continue
        if _is_blacked_out_poly(reg.poly):
            continue
        pts = _poly_to_pts(reg.poly)
        if pts is not None:
            cv2.polylines(region_layer, [pts], isClosed=True, color=COLOR_REGION, thickness=1, lineType=cv2.LINE_AA)
    cv2.addWeighted(region_layer, 0.55, img, 0.45, 0, img)

    # 2. Tight individual Words (Blue, 1px) — skip redacted [PII_*] words & blacked-out regions
    for line in doc.lines:
        for w in line.words:
            if _is_redacted_text(w.text) or _is_blacked_out_poly(w.poly):
                continue
            pts = _poly_to_pts(w.poly)
            if pts is not None:
                cv2.polylines(img, [pts], isClosed=True, color=COLOR_WORD, thickness=1, lineType=cv2.LINE_AA)

    # 3. Tight Lines (Green, 1px, 65% blend) — skip lines that are entirely redacted [PII_*]
    line_layer = img.copy()
    for line in doc.lines:
        if _is_redacted_text(line.text) and all(_is_redacted_text(w.text) for w in line.words):
            continue
        if _is_blacked_out_poly(line.poly):
            continue
        pts = _poly_to_pts(line.poly)
        if pts is not None:
            cv2.polylines(line_layer, [pts], isClosed=True, color=COLOR_LINE, thickness=1, lineType=cv2.LINE_AA)
    cv2.addWeighted(line_layer, 0.65, img, 0.35, 0, img)

    # 4. Key-Value Fields (Magenta, 2px — box-only, skip redacted [PII_*] fields)
    for fld in doc.fields:
        if _is_redacted_text(str(fld.value or "")) or _is_blacked_out_poly(fld.value_poly):
            continue
        pts = _poly_to_pts(fld.value_poly)
        if pts is not None:
            cv2.polylines(img, [pts], isClosed=True, color=COLOR_FIELD, thickness=2, lineType=cv2.LINE_AA)

    # 5. Visual Marks: QR, Stamps, Signatures, Photos (Red, 2px — skip blacked-out QR/photo/signature marks)
    for mk in doc.marks:
        if _is_blacked_out_poly(mk.poly) or (mk.type == "qr" and "[PII_" in str(mk.decoded or "")):
            continue
        pts = _poly_to_pts(mk.poly)
        if pts is not None:
            cv2.polylines(img, [pts], isClosed=True, color=COLOR_MARK, thickness=2, lineType=cv2.LINE_AA)

    # Re-apply solid black PII blackout pixels on top so no surrounding line/region border bleeds across a redacted mask
    if black_mask is not None and np.any(black_mask):
        img[black_mask] = [15, 15, 15] if len(img.shape) == 3 else 15

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, img)
    return output_path


def visualize_annotations(input_dir: str, json_or_dir: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    json_files = (
        sorted(glob.glob(os.path.join(json_or_dir, "**", "*.json"), recursive=True))
        if os.path.isdir(json_or_dir)
        else ([json_or_dir] if os.path.isfile(json_or_dir) else [])
    )

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if raw.get("schema") != "doc-qa-kve/0.1":
                continue
            doc = PageDocument.model_validate(raw)
        except Exception:
            continue

        candidate_paths = [
            os.path.join(os.path.dirname(jf), doc.image.file),
            os.path.join(input_dir, doc.image.file),
            os.path.join(input_dir, doc.page_id, doc.image.file),
        ]
        img_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        if img_path:
            render_overlay(img_path, doc, os.path.join(out_dir, f"{doc.page_id}_overlay.png"))

    return out_dir


def _poly_to_pts(poly):
    if not poly or len(poly) != 4:
        return None
    return np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
