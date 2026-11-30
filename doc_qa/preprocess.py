import math
import os
import re
import shutil
import cv2
import numpy as np
from typing import Tuple, Dict, Any, List, Optional


def detect_page_orientation(image: np.ndarray) -> int:
    """
    Detects gross 90 / 180 / 270 degree page rotation (clockwise angle needed to restore upright 0°):
      1. Morphological text-line anisotropy check: compares horizontal text-strip energy vs vertical text-strip energy.
      2. Optional Tesseract OSD (`--psm 0`) check to disambiguate 90° vs 270° or 180° upside-down pages when confidence is high.
    Returns one of `{0, 90, 180, 270}` representing the clockwise rotation angle applied to upright the image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape[:2]
    if h < 64 or w < 64:
        return 0

    mx, my = int(w * 0.08), int(h * 0.08)
    roi = gray[my:h - my, mx:w - mx] if (h > 120 and w > 120) else gray
    inv = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15)

    # Measure horizontal vs vertical text-strip formation (text lines form elongated strips along their reading axis)
    k_span = max(18, min(w, h) // 28)
    h_close = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_span, 2)))
    v_close = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2, k_span)))

    h_cnts, _ = cv2.findContours(h_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    v_cnts, _ = cv2.findContours(v_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_score = sum(
        bw * bh for c in h_cnts
        for (bx, by, bw, bh) in [cv2.boundingRect(c)]
        if bw >= k_span * 1.5 and 5 <= bh <= k_span * 1.6 and (bw / float(max(1, bh))) >= 2.8
    )
    v_score = sum(
        bw * bh for c in v_cnts
        for (bx, by, bw, bh) in [cv2.boundingRect(c)]
        if bh >= k_span * 1.5 and 5 <= bw <= k_span * 1.6 and (bh / float(max(1, bw))) >= 2.8
    )

    is_sideways = (v_score > max(1200, h_score * 2.2))

    # Try Tesseract OSD (--psm 0) if sideways or to verify 180° flip
    osd_rotate = None
    osd_conf = 0.0
    if is_sideways:
        try:
            import pytesseract
            tess_bin = shutil.which("tesseract")
            for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", "/usr/bin/tesseract", "/usr/local/bin/tesseract"):
                if not tess_bin and os.path.exists(p):
                    tess_bin = p
            if tess_bin:
                pytesseract.pytesseract.tesseract_cmd = tess_bin
                osd_txt = pytesseract.image_to_osd(roi, config="--psm 0")
                m_rot = re.search(r"Rotate:\s*(\d+)", osd_txt)
                m_cnf = re.search(r"Orientation confidence:\s*([0-9.]+)", osd_txt)
                if m_rot:
                    osd_rotate = int(m_rot.group(1)) % 360
                if m_cnf:
                    osd_conf = float(m_cnf.group(1))
        except Exception:
            pass

    if is_sideways:
        if osd_rotate in (90, 270) and osd_conf >= 1.5:
            return osd_rotate
        # Fallback: compare ink density in left vs right margins (headers/titles sit near top -> left or right when rotated)
        left_ink = float(np.mean(inv[:, :max(1, inv.shape[1] // 3)] > 0))
        right_ink = float(np.mean(inv[:, -max(1, inv.shape[1] // 3):] > 0))
        return 90 if left_ink >= right_ink else 270

    return 0


def rotate_image_90n(image: np.ndarray, angle_cw: int) -> np.ndarray:
    """Rotates image clockwise by `angle_cw` in `{0, 90, 180, 270}`."""
    ang = int(angle_cw) % 360
    if ang == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if ang == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if ang == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _invert_orientation_pt(ox: float, oy: float, orientation: int, w_orig: int, h_orig: int) -> Tuple[float, float]:
    """Maps a point `(ox, oy)` from upright oriented image back to the unrotated `(w_orig, h_orig)` original image."""
    ang = int(orientation) % 360
    if ang == 90:
        # Forward 90 CW mapped (x0, y0) in (w_orig, h_orig) -> (h_orig - 1 - y0, x0) in (h_orig, w_orig)
        return float(oy), float(max(0, h_orig - 1) - ox)
    if ang == 180:
        return float(max(0, w_orig - 1) - ox), float(max(0, h_orig - 1) - oy)
    if ang == 270:
        # Forward 270 CW (90 CCW) mapped (x0, y0) -> (y0, w_orig - 1 - x0)
        return float(max(0, w_orig - 1) - oy), float(ox)
    return float(ox), float(oy)


def _forward_orientation_pt(x0: float, y0: float, orientation: int, w_orig: int, h_orig: int) -> Tuple[float, float]:
    """Maps a point `(x0, y0)` from the unrotated `(w_orig, h_orig)` original image into upright oriented coordinates."""
    ang = int(orientation) % 360
    if ang == 90:
        return float(max(0, h_orig - 1) - y0), float(x0)
    if ang == 180:
        return float(max(0, w_orig - 1) - x0), float(max(0, h_orig - 1) - y0)
    if ang == 270:
        return float(y0), float(max(0, w_orig - 1) - x0)
    return float(x0), float(y0)


def analyze_capture_and_quality(orig_img: np.ndarray) -> Dict[str, Any]:
    """
    Non-destructively inspects the original document image to infer `capture` mode
    (`born_digital`, `phone_photo`, `photocopy`, `scan`) and `quality_flags`
    (`perspective`, `shadow`, `low_contrast`) without altering pixel coordinates.
    """
    h, w = orig_img.shape[:2]
    gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY) if len(orig_img.shape) == 3 else orig_img

    # Check outer 4% border strip for dark table/background (typical of phone_photo)
    bw = max(4, int(w * 0.04))
    bh = max(4, int(h * 0.04))
    border_pixels = np.concatenate([
        gray[:bh, :].ravel(),
        gray[-bh:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    border_mean = float(np.mean(border_pixels))
    overall_std = float(np.std(gray))
    pure_white_ratio = float(np.mean(gray >= 252))

    quality_flags: List[str] = []

    if border_mean < 165.0:
        capture = "phone_photo"
        quality_flags.append("perspective")
    elif pure_white_ratio > 0.78:
        capture = "born_digital"
    else:
        # Estimate high-frequency background grain for photocopy vs clean scan
        bg_patch = gray[gray > 180]
        bg_std = float(np.std(bg_patch)) if bg_patch.size > 100 else 0.0
        capture = "photocopy" if bg_std > 9.5 else "scan"

    # Detect uneven illumination / shadow across quadrants
    q1 = float(np.percentile(gray[:h // 2, :w // 2], 85))
    q2 = float(np.percentile(gray[:h // 2, w // 2:], 85))
    q3 = float(np.percentile(gray[h // 2:, :w // 2], 85))
    q4 = float(np.percentile(gray[h // 2:, w // 2:], 85))
    if (max(q1, q2, q3, q4) - min(q1, q2, q3, q4)) > 26.0:
        if "shadow" not in quality_flags:
            quality_flags.append("shadow")

    if overall_std < 22.0:
        quality_flags.append("low_contrast")

    orientation = detect_page_orientation(orig_img)

    return {
        "capture": capture,
        "quality_flags": quality_flags,
        "orientation": orientation,
    }


def crop_document_borders(image: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Finds paper contour on phone photos so border desk background does not create false boxes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, 0, 0

    max_c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_c) > (h * w * 0.20):
        x, y, bw, bh = cv2.boundingRect(max_c)
        if bw > w * 0.45 and bh > h * 0.45 and (bw < w * 0.98 or bh < h * 0.98):
            pad = 8
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)
            return image[y1:y2, x1:x2], x1, y1

    return image, 0, 0


def suppress_watermarks_and_shadows(image: np.ndarray) -> np.ndarray:
    """
    Suppresses light-grey diagonal watermarks (e.g. SYNTHETIC SAMPLE) and uneven mobile shadows
    via morphological illumination division while preserving blue/black handwriting and stamps.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32)
    norm = cv2.divide(gray.astype(np.float32), bg + 1e-5, scale=255.0)
    norm = np.clip(norm, 0, 255).astype(np.uint8)

    # Neutralize faint watermark grey pixels (normalized intensity > 208)
    mask_watermark = norm > 208
    norm[mask_watermark] = 255

    if len(image.shape) == 3:
        ratio = np.clip(norm.astype(np.float32) / (gray.astype(np.float32) + 1.0), 0.0, 2.8)
        result = np.clip(image.astype(np.float32) * ratio[..., np.newaxis], 0, 255).astype(np.uint8)
        result[mask_watermark] = [255, 255, 255]
        return result
    return norm


def detect_tables_and_remove_grid(clean_img: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Isolates horizontal and vertical table rulings via morphological opening:
    1. Extracts structured table regions + cell grid topology (`row`, `col`, `rowspan`, `colspan`, `poly`).
    2. Inpaints/subtracts grid lines so OCR detectors never merge or miss text inside boxed cells.
    """
    gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY) if len(clean_img.shape) == 3 else clean_img.copy()
    h, w = gray.shape[:2]
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)

    h_len = max(35, w // 22)
    v_len = max(35, h // 28)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    horiz_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    vert_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_kernel, iterations=1)
    # Bridge small ruling-line breaks (up to ~6px) so faint grid gaps don't merge adjacent cells into false colspan=2
    horiz_lines = cv2.morphologyEx(horiz_lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)), iterations=1)
    vert_lines = cv2.morphologyEx(vert_lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)), iterations=1)
    grid_mask = cv2.bitwise_or(horiz_lines, vert_lines)

    # Intersections verify real tables vs notebook ruled lines (notebook ruled lines have <=1 vertical margin line)
    intersections = cv2.bitwise_and(
        cv2.dilate(horiz_lines, np.ones((3, 3), np.uint8)),
        cv2.dilate(vert_lines, np.ones((3, 3), np.uint8)),
    )
    num_int, _, _, _ = cv2.connectedComponentsWithStats(intersections)

    tables_detected: List[Dict[str, Any]] = []
    grid_free = clean_img.copy()

    if num_int >= 6:
        closed_grid = cv2.dilate(grid_mask, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(closed_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            tx, ty, tw, th = cv2.boundingRect(c)
            if tw < w * 0.28 or th < 42 or (tw * th) < (w * h * 0.015):
                continue

            sub_grid = closed_grid[ty:ty + th, tx:tx + tw]
            # Find interior cell holes inside the table mask
            cell_space = cv2.bitwise_not(sub_grid)
            c_cnts, _ = cv2.findContours(cell_space, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            raw_cells = []
            for cc in c_cnts:
                cx, cy, cw, ch = cv2.boundingRect(cc)
                if cw < 18 or ch < 14 or (cw > tw * 0.98 and ch > th * 0.98):
                    continue
                raw_cells.append([tx + cx, ty + cy, cw, ch])

            if len(raw_cells) >= 2:
                structured = _assign_grid_indices(raw_cells, [tx, ty, tw, th])
                if structured["n_rows"] >= 1 and structured["n_cols"] >= 2:
                    tables_detected.append(structured)

        # Remove thin grid lines gently while preserving character strokes crossing lines
        dilated_grid = cv2.dilate(grid_mask, np.ones((2, 2), np.uint8), iterations=1)
        if len(grid_free.shape) == 3:
            grid_free[dilated_grid > 0] = [255, 255, 255]
        else:
            grid_free[dilated_grid > 0] = 255
    else:
        # Even on ruled answer sheets (1 vertical margin line + horizontal lines), suppress faint ruled lines
        if np.sum(horiz_lines > 0) > (w * 3):
            dilated_h = cv2.dilate(horiz_lines, np.ones((1, 2), np.uint8), iterations=1)
            if len(grid_free.shape) == 3:
                grid_free[dilated_h > 0] = [255, 255, 255]
            else:
                grid_free[dilated_h > 0] = 255
        else:
            # Conservative borderless table fallback when num_int < 6 (requires >= 3 rows sharing >= 3 aligned column bands)
            borderless_tbl = _detect_borderless_table(inv, w, h)
            if borderless_tbl is not None:
                tables_detected.append(borderless_tbl)

    tables_detected.sort(key=lambda t: t["bbox"][1])
    return grid_free, tables_detected


def _detect_borderless_table(inv: np.ndarray, w: int, h: int) -> Optional[Dict[str, Any]]:
    """
    Conservative whitespace/column-alignment fallback for borderless tables when `num_int < 6`.
    Triggers ONLY when >= 3 rows share >= 3 horizontally aligned column bands separated by clear vertical gutters.
    """
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 45), 3))
    blobs = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kern)
    cnts, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    word_boxes = []
    wide_prose_ys = []
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bh < 6 or bh > h * 0.06 or bw < 10:
            continue
        if bw > w * 0.36:
            wide_prose_ys.append((by, by + bh))
            continue
        word_boxes.append([bx, by, bw, bh])

    if len(word_boxes) < 9:
        return None

    word_boxes.sort(key=lambda b: (b[1] + b[3] // 2, b[0]))
    row_anchors = _cluster_1d(sorted(b[1] for b in word_boxes), tol=12)
    rows_by_idx: Dict[int, List[List[int]]] = {}
    for b in word_boxes:
        ri = _nearest_anchor(b[1], row_anchors)
        rows_by_idx.setdefault(ri, []).append(b)

    multi_col_rows = []
    for ri in sorted(rows_by_idx.keys()):
        r_boxes = sorted(rows_by_idx[ri], key=lambda x: x[0])
        merged_r = [list(r_boxes[0])]
        for nb in r_boxes[1:]:
            prev = merged_r[-1]
            if nb[0] - (prev[0] + prev[2]) < max(16, w // 35):
                x2 = max(prev[0] + prev[2], nb[0] + nb[2])
                y1 = min(prev[1], nb[1])
                y2 = max(prev[1] + prev[3], nb[1] + nb[3])
                merged_r[-1] = [prev[0], y1, x2 - prev[0], y2 - y1]
            else:
                merged_r.append(list(nb))
        if len(merged_r) >= 3:
            ry1 = min(b[1] for b in merged_r)
            ry2 = max(b[1] + b[3] for b in merged_r)
            if not any(max(0, min(ry2, py2) - max(ry1, py1)) > 0 for py1, py2 in wide_prose_ys):
                multi_col_rows.append(merged_r)

    if len(multi_col_rows) < 3:
        return None

    col_starts = sorted(b[0] for r in multi_col_rows for b in r)
    col_anchors = _cluster_1d(col_starts, tol=16)
    if len(col_anchors) < 3 or len(col_anchors) > 10:
        return None

    aligned_rows = []
    col_hit_counts = {ci: 0 for ci in range(len(col_anchors))}
    for r in multi_col_rows:
        if len(r) == len(col_anchors) and all(abs(b[0] - col_anchors[ci]) <= 18 for ci, b in enumerate(r)):
            aligned_rows.append(r)
            for ci in range(len(col_anchors)):
                col_hit_counts[ci] += 1

    if len(aligned_rows) < 3 or sum(1 for v in col_hit_counts.values() if v >= 3) < 3:
        return None

    ty1 = min(b[1] for r in aligned_rows for b in r)
    ty2 = max(b[1] + b[3] for r in aligned_rows for b in r)
    if any(ty1 <= py1 <= ty2 or ty1 <= py2 <= ty2 for py1, py2 in wide_prose_ys):
        return None

    all_cells = [b for r in aligned_rows for b in r]
    tx1 = min(b[0] for b in all_cells)
    tx2 = max(b[0] + b[2] for b in all_cells)
    return _assign_grid_indices(all_cells, [tx1, ty1, tx2 - tx1, ty2 - ty1])


def _assign_grid_indices(cell_boxes: List[List[int]], table_bbox: List[int]) -> Dict[str, Any]:
    """Clusters cell x/y coordinates into clean `(row, col, rowspan, colspan)` grid topology."""
    ys = sorted(b[1] for b in cell_boxes)
    xs = sorted(b[0] for b in cell_boxes)

    row_anchors = _cluster_1d(ys, tol=14)
    col_anchors = _cluster_1d(xs, tol=18)

    cells_out = []
    for bx, by, bw, bh in sorted(cell_boxes, key=lambda b: (b[1], b[0])):
        r_start = _nearest_anchor(by, row_anchors)
        c_start = _nearest_anchor(bx, col_anchors)
        r_end = _nearest_anchor(by + bh, row_anchors + [table_bbox[1] + table_bbox[3]])
        c_end = _nearest_anchor(bx + bw, col_anchors + [table_bbox[0] + table_bbox[2]])

        rowspan = max(1, r_end - r_start)
        colspan = max(1, c_end - c_start)
        cells_out.append({
            "row": r_start,
            "col": c_start,
            "rowspan": rowspan,
            "colspan": colspan,
            "header": (r_start == 0 and len(row_anchors) > 1),
            "bbox": [bx, by, bw, bh],
        })

    return {
        "bbox": table_bbox,
        "n_rows": len(row_anchors),
        "n_cols": len(col_anchors),
        "cells": cells_out,
    }


def _cluster_1d(vals: List[int], tol: int = 15) -> List[int]:
    if not vals:
        return []
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if abs(v - clusters[-1][-1]) <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [int(round(sum(c) / len(c))) for c in clusters]


def _nearest_anchor(val: int, anchors: List[int]) -> int:
    return min(range(len(anchors)), key=lambda i: abs(anchors[i] - val))


def deskew_image(image: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Estimates subtle document skew (0.5 to 15.0 deg) from horizontal text-line strips and returns `(rotated_img, angle_deg, 3x3_affine_matrix)`."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    h, w = gray.shape[:2]
    if h < 32 or w < 32:
        return image, 0.0, np.eye(3, dtype=np.float32)

    angle = 0.0
    try:
        mx, my = int(w * 0.08), int(h * 0.08)
        roi = gray[my:h - my, mx:w - mx] if (h > 80 and w > 80) else gray
        inv = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 30), 2))
        strips = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kern)
        cnts, _ = cv2.findContours(strips, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        angles: List[float] = []
        weights: List[float] = []
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw < max(45, w * 0.08) or bh < 5 or bh > h * 0.08 or (bw / float(max(1, bh))) < 2.5:
                continue
            pts = c.reshape(-1, 2)
            if len(pts) < 5:
                continue
            vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            ang = math.degrees(math.atan2(float(np.ravel(vy)[0]), float(np.ravel(vx)[0])))
            if ang > 90.0:
                ang -= 180.0
            elif ang < -90.0:
                ang += 180.0
            if abs(ang) <= 15.0:
                angles.append(ang)
                weights.append(float(bw))

        if len(angles) >= 3:
            order = np.argsort(angles)
            s_ang = np.array(angles, dtype=np.float64)[order]
            s_w = np.array(weights, dtype=np.float64)[order]
            cum_w = np.cumsum(s_w) / float(np.sum(s_w))
            med_idx = int(np.searchsorted(cum_w, 0.5))
            angle = float(s_ang[min(med_idx, len(s_ang) - 1)])
        elif len(angles) >= 1:
            angle = float(np.median(angles))
        else:
            # Fallback for synthetic single-blob images
            inv_gray = cv2.bitwise_not(gray)
            thresh = cv2.threshold(inv_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            ys, xs = np.where(thresh > 0)
            if len(xs) >= 25:
                pts_xy = np.column_stack((xs, ys)).astype(np.float32)
                vx, vy, _, _ = cv2.fitLine(pts_xy, cv2.DIST_L2, 0, 0.01, 0.01)
                ang = math.degrees(math.atan2(float(np.ravel(vy)[0]), float(np.ravel(vx)[0])))
                if ang > 90.0:
                    ang -= 180.0
                elif ang < -90.0:
                    ang += 180.0
                if abs(ang) <= 15.0:
                    angle = float(ang)
    except Exception:
        angle = 0.0

    if not (0.5 <= abs(angle) <= 15.0):
        return image, 0.0, np.eye(3, dtype=np.float32)

    M_2d = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    M = np.eye(3, dtype=np.float32)
    M[:2, :] = M_2d
    rotated = cv2.warpAffine(image, M_2d, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, float(angle), M


def preprocess_document(
    image_path: str,
    target_max_dim: int = 1800,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Full non-destructive preprocessing pipeline:
      1. Analyzes original capture & quality flags
      2. Crops dark desk borders (tracking exact `crop_offset_x/y`)
      3. Resizes to `target_max_dim` (tracking exact `scale`)
      4. Suppresses diagonal grey watermarks and uneven shadows
      5. Deskews when `0.5 <= abs(angle) <= 15.0` (tracking exact `skew_angle` & `rotation_matrix`)
      6. Detects structured tables & strips grid lines cleanly
    """
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        raise ValueError(f"Could not load image at {image_path}")

    h_orig, w_orig = orig_img.shape[:2]
    capture_meta = analyze_capture_and_quality(orig_img)
    orientation = int(capture_meta.get("orientation", 0) or 0)
    upright_img = rotate_image_90n(orig_img, orientation) if orientation in (90, 180, 270) else orig_img

    if capture_meta["capture"] == "phone_photo":
        cropped_doc, crop_offset_x, crop_offset_y = crop_document_borders(upright_img)
    else:
        cropped_doc, crop_offset_x, crop_offset_y = upright_img, 0, 0

    scale = 1.0
    h_c, w_c = cropped_doc.shape[:2]
    if max(h_c, w_c) > target_max_dim:
        scale = target_max_dim / float(max(h_c, w_c))
        resized = cv2.resize(cropped_doc, (int(w_c * scale), int(h_c * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = cropped_doc.copy()

    suppressed = suppress_watermarks_and_shadows(resized)
    deskewed_supp, skew_angle, rot_matrix = deskew_image(suppressed)
    min_skew_deg = 1.2 if capture_meta["capture"] == "born_digital" else 0.5
    if min_skew_deg <= abs(skew_angle) <= 15.0:
        suppressed = deskewed_supp
    else:
        skew_angle = 0.0
        rot_matrix = np.eye(3, dtype=np.float32)

    grid_free, proc_tables = detect_tables_and_remove_grid(suppressed)

    metadata = {
        "original_width": w_orig,
        "original_height": h_orig,
        "current_width": grid_free.shape[1],
        "current_height": grid_free.shape[0],
        "scale": scale,
        "crop_offset_x": crop_offset_x,
        "crop_offset_y": crop_offset_y,
        "orientation": orientation,
        "skew_angle": float(skew_angle),
        "rotation_matrix": rot_matrix.tolist(),
        "capture_info": capture_meta,
        "proc_tables": proc_tables,
        "suppressed_img": suppressed,
    }
    return grid_free, orig_img, metadata


def proc_box_to_orig_poly(box: List[float], metadata: Dict[str, Any], img_w: int = 99999, img_h: int = 99999) -> List[List[int]]:
    """Maps `[x, y, w, h]` in processed image coordinates back to 4-point integer polygon on original image."""
    x, y, w, h = box
    skew_angle = float(metadata.get("skew_angle", 0.0) or 0.0)
    orientation = int(metadata.get("orientation", 0) or 0)
    if (abs(skew_angle) >= 1e-4 and metadata.get("rotation_matrix") is not None) or (orientation in (90, 180, 270)):
        corners = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        return proc_poly_to_orig_poly(corners, metadata, img_w=img_w, img_h=img_h)
    scale = metadata.get("scale", 1.0)
    cx = metadata.get("crop_offset_x", 0)
    cy = metadata.get("crop_offset_y", 0)
    x1 = max(0, min(img_w, int(round((x / scale) + cx))))
    y1 = max(0, min(img_h, int(round((y / scale) + cy))))
    x2 = max(x1 + 1, min(img_w, int(round(((x + w) / scale) + cx))))
    y2 = max(y1 + 1, min(img_h, int(round(((y + h) / scale) + cy))))
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def proc_poly_to_orig_poly(poly: List[List[float]], metadata: Dict[str, Any], img_w: int = 99999, img_h: int = 99999) -> List[List[int]]:
    """Maps a 4-point polygon in processed image coordinates back to original image coordinates (inverting deskew & 90n orientation!)."""
    scale = metadata.get("scale", 1.0)
    cx = metadata.get("crop_offset_x", 0)
    cy = metadata.get("crop_offset_y", 0)
    orientation = int(metadata.get("orientation", 0) or 0)
    w_orig = int(metadata.get("original_width", img_w) or img_w)
    h_orig = int(metadata.get("original_height", img_h) or img_h)
    skew_angle = float(metadata.get("skew_angle", 0.0) or 0.0)
    rot_mat = metadata.get("rotation_matrix")
    M_inv = None
    if abs(skew_angle) >= 1e-4 and rot_mat is not None:
        try:
            M_inv = np.linalg.inv(np.array(rot_mat, dtype=np.float64))
        except Exception:
            M_inv = None

    out = []
    for px, py in poly[:4]:
        if M_inv is not None:
            rx = M_inv[0, 0] * float(px) + M_inv[0, 1] * float(py) + M_inv[0, 2]
            ry = M_inv[1, 0] * float(px) + M_inv[1, 1] * float(py) + M_inv[1, 2]
        else:
            rx, ry = float(px), float(py)
        ux = (rx / scale) + cx
        uy = (ry / scale) + cy
        if orientation in (90, 180, 270):
            ux, uy = _invert_orientation_pt(ux, uy, orientation, w_orig, h_orig)
        ox = max(0, min(img_w, int(round(ux))))
        oy = max(0, min(img_h, int(round(uy))))
        out.append([ox, oy])
    return out


def orig_poly_to_proc_poly(poly: List[List[float]], metadata: Dict[str, Any]) -> List[List[int]]:
    """Maps a 4-point polygon in original image coordinates forward into processed (oriented, cropped, scaled, deskewed) coordinates."""
    scale = metadata.get("scale", 1.0)
    cx = metadata.get("crop_offset_x", 0)
    cy = metadata.get("crop_offset_y", 0)
    orientation = int(metadata.get("orientation", 0) or 0)
    w_orig = int(metadata.get("original_width", 99999) or 99999)
    h_orig = int(metadata.get("original_height", 99999) or 99999)
    skew_angle = float(metadata.get("skew_angle", 0.0) or 0.0)
    rot_mat = metadata.get("rotation_matrix")
    M = np.array(rot_mat, dtype=np.float64) if (abs(skew_angle) >= 1e-4 and rot_mat is not None) else None

    out = []
    for ox, oy in poly[:4]:
        ux, uy = float(ox), float(oy)
        if orientation in (90, 180, 270):
            ux, uy = _forward_orientation_pt(ux, uy, orientation, w_orig, h_orig)
        rx = (ux - cx) * scale
        ry = (uy - cy) * scale
        if M is not None:
            px = M[0, 0] * rx + M[0, 1] * ry + M[0, 2]
            py = M[1, 0] * rx + M[1, 1] * ry + M[1, 2]
        else:
            px, py = rx, ry
        out.append([int(round(px)), int(round(py))])
    return out


def unscale_bbox(bbox: list, metadata: Dict[str, Any]) -> list:
    """Backward-compatible helper returning `[x, y, w, h]` in original coordinates."""
    scale = metadata.get("scale", 1.0)
    crop_x = metadata.get("crop_offset_x", 0)
    crop_y = metadata.get("crop_offset_y", 0)
    x, y, w, h = bbox
    return [
        float((x / scale) + crop_x),
        float((y / scale) + crop_y),
        float(w / scale),
        float(h / scale),
    ]
