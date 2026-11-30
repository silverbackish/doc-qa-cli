import glob
import json
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import List, Dict, Any, Union, Optional

from .schema import PageDocument


# Canonical Karmyug AI COCO / Pascal VOC Category Registry
COCO_CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "title", "supercategory": "region"},
    {"id": 2, "name": "header", "supercategory": "region"},
    {"id": 3, "name": "paragraph", "supercategory": "region"},
    {"id": 4, "name": "table", "supercategory": "region"},
    {"id": 5, "name": "form_field", "supercategory": "region"},
    {"id": 6, "name": "formula", "supercategory": "region"},
    {"id": 7, "name": "list", "supercategory": "region"},
    {"id": 8, "name": "footer", "supercategory": "region"},
    {"id": 9, "name": "margin_note", "supercategory": "region"},
    {"id": 10, "name": "page_number", "supercategory": "region"},
    {"id": 11, "name": "caption", "supercategory": "region"},
    {"id": 12, "name": "qr", "supercategory": "mark"},
    {"id": 13, "name": "stamp", "supercategory": "mark"},
    {"id": 14, "name": "signature", "supercategory": "mark"},
    {"id": 15, "name": "photo", "supercategory": "mark"},
    {"id": 16, "name": "line", "supercategory": "ocr"},
    {"id": 17, "name": "word", "supercategory": "ocr"},
    {"id": 18, "name": "kv_field", "supercategory": "kve"},
    {"id": 19, "name": "table_cell", "supercategory": "table"},
]

CATEGORY_NAME_TO_ID: Dict[str, int] = {c["name"]: c["id"] for c in COCO_CATEGORIES}


def _poly_to_coco_geometry(poly: List[List[int]], w_img: int, h_img: int):
    """Converts a 4-point polygon `[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` to COCO `(bbox [x,y,w,h], segmentation [[x1,y1,...]], area)`."""
    xs = [max(0, min(w_img, int(round(p[0])))) for p in poly[:4]]
    ys = [max(0, min(h_img, int(round(p[1])))) for p in poly[:4]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    bw = max(1, xmax - xmin)
    bh = max(1, ymax - ymin)
    seg = []
    for x, y in zip(xs, ys):
        seg.extend([int(x), int(y)])
    # Shoelace polygon area (fallback to bbox area if degenerate)
    area = 0.0
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    area = abs(area) * 0.5
    if area < 1.0:
        area = float(bw * bh)
    return [int(xmin), int(ymin), int(bw), int(bh)], [seg], round(float(area), 2)


def _load_docs_from_input(docs_or_dir: Union[List[PageDocument], str]) -> List[PageDocument]:
    if isinstance(docs_or_dir, list):
        return docs_or_dir
    if not os.path.exists(docs_or_dir):
        return []
    json_files = (
        [docs_or_dir]
        if os.path.isfile(docs_or_dir)
        else sorted(glob.glob(os.path.join(docs_or_dir, "**", "*.json"), recursive=True))
    )
    docs: List[PageDocument] = []
    for jf in json_files:
        if os.path.basename(jf) in ("coco_annotations.json", "audit_summary.json", "qa_records.json", "qa_audit.json"):
            continue
        try:
            with open(jf, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw.get("schema") == "doc-qa-kve/0.1":
                docs.append(PageDocument.model_validate(raw))
        except Exception:
            continue
    return docs


def export_coco_json(
    docs_or_dir: Union[List[PageDocument], str],
    output_json_path: str,
    include_words: bool = True,
) -> Dict[str, Any]:
    """
    Exports a batch of `PageDocument` bundles into a single standard COCO JSON file (`coco_annotations.json`)
    containing `info`, `images`, `categories`, and `annotations` with `[x, y, w, h]` `bbox`, 4-pt `segmentation`,
    and rich `attributes` (`text`, `script`, `mode`, `kv_key`, `normalised`, `state`, and table cell `(row, col)`).
    """
    docs = _load_docs_from_input(docs_or_dir)

    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    ann_id = 1

    for img_id, doc in enumerate(docs, start=1):
        w_img = max(1, int(doc.image.width))
        h_img = max(1, int(doc.image.height))
        coco_images.append({
            "id": img_id,
            "page_id": doc.page_id,
            "file_name": f"{doc.page_id}/{doc.image.file}",
            "width": w_img,
            "height": h_img,
            "doc_type": doc.meta.doc_type,
            "family": doc.meta.family,
            "languages": doc.meta.languages,
            "scripts": doc.meta.scripts,
            "orientation": doc.meta.orientation,
            "pii": doc.meta.pii,
        })

        line_map = {l.id: l for l in doc.lines}

        # 1. Layout Regions
        for reg in doc.regions:
            if not reg.poly or len(reg.poly) != 4:
                continue
            cat_id = CATEGORY_NAME_TO_ID.get(reg.type, CATEGORY_NAME_TO_ID["paragraph"])
            bbox, seg, area = _poly_to_coco_geometry(reg.poly, w_img, h_img)
            reg_text = " ".join(line_map[lid].text for lid in reg.lines if lid in line_map).strip()
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": bbox,
                "segmentation": seg,
                "area": area,
                "iscrowd": 0,
                "attributes": {
                    "layer": "region",
                    "element_id": reg.id,
                    "region_type": reg.type,
                    "order": reg.order,
                    "text": reg.latex if reg.type == "formula" and reg.latex else reg_text,
                },
            })
            ann_id += 1

        # 2. Visual Marks (QR, Stamp, Signature, Photo)
        for m_idx, mk in enumerate(doc.marks, start=1):
            if not mk.poly or len(mk.poly) != 4:
                continue
            cat_id = CATEGORY_NAME_TO_ID.get(mk.type, CATEGORY_NAME_TO_ID["stamp"])
            bbox, seg, area = _poly_to_coco_geometry(mk.poly, w_img, h_img)
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": bbox,
                "segmentation": seg,
                "area": area,
                "iscrowd": 0,
                "attributes": {
                    "layer": "mark",
                    "element_id": f"m{m_idx}",
                    "mark_type": mk.type,
                    "over_text": mk.over_text,
                    "decoded": mk.decoded,
                    "text": mk.text,
                },
            })
            ann_id += 1

        # 3. Table Cells
        for tbl in doc.tables:
            for c_idx, cell in enumerate(tbl.cells, start=1):
                if not cell.poly or len(cell.poly) != 4:
                    continue
                bbox, seg, area = _poly_to_coco_geometry(cell.poly, w_img, h_img)
                cell_txt = " ".join(line_map[lid].text for lid in cell.lines if lid in line_map).strip()
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": CATEGORY_NAME_TO_ID["table_cell"],
                    "bbox": bbox,
                    "segmentation": seg,
                    "area": area,
                    "iscrowd": 0,
                    "attributes": {
                        "layer": "table_cell",
                        "table_id": tbl.id,
                        "row": cell.row,
                        "col": cell.col,
                        "rowspan": cell.rowspan,
                        "colspan": cell.colspan,
                        "header": cell.header,
                        "text": cell_txt,
                    },
                })
                ann_id += 1

        # 4. Key-Value Fields
        for f_idx, fld in enumerate(doc.fields, start=1):
            if not fld.value_poly or len(fld.value_poly) != 4:
                continue
            bbox, seg, area = _poly_to_coco_geometry(fld.value_poly, w_img, h_img)
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": CATEGORY_NAME_TO_ID["kv_field"],
                "bbox": bbox,
                "segmentation": seg,
                "area": area,
                "iscrowd": 0,
                "attributes": {
                    "layer": "kv_field",
                    "element_id": f"f{f_idx}",
                    "kv_key": fld.key,
                    "text": fld.value,
                    "normalised": fld.normalised,
                    "state": fld.state,
                    "key_lines": fld.key_lines,
                    "value_lines": fld.value_lines,
                },
            })
            ann_id += 1

        # 5. Text Lines & Words
        for ln in doc.lines:
            if ln.poly and len(ln.poly) == 4:
                bbox, seg, area = _poly_to_coco_geometry(ln.poly, w_img, h_img)
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": CATEGORY_NAME_TO_ID["line"],
                    "bbox": bbox,
                    "segmentation": seg,
                    "area": area,
                    "iscrowd": 0,
                    "attributes": {
                        "layer": "line",
                        "element_id": ln.id,
                        "text": ln.text,
                        "script": ln.script,
                        "mode": ln.mode,
                    },
                })
                ann_id += 1

            if include_words:
                for w in ln.words:
                    if not w.poly or len(w.poly) != 4:
                        continue
                    bbox, seg, area = _poly_to_coco_geometry(w.poly, w_img, h_img)
                    coco_annotations.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": CATEGORY_NAME_TO_ID["word"],
                        "bbox": bbox,
                        "segmentation": seg,
                        "area": area,
                        "iscrowd": 0,
                        "attributes": {
                            "layer": "word",
                            "element_id": w.id,
                            "line_id": ln.id,
                            "text": w.text,
                            "script": ln.script,
                            "mode": ln.mode,
                        },
                    })
                    ann_id += 1

    coco_payload = {
        "info": {
            "description": "Karmyug AI Multilingual OCR & KVE Dataset (doc-qa-kve/0.1)",
            "version": "0.1",
            "contributor": "Karmyug Data Solutions Pvt. Ltd.",
        },
        "images": coco_images,
        "categories": COCO_CATEGORIES,
        "annotations": coco_annotations,
    }

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_payload, f, ensure_ascii=False, indent=2)

    return coco_payload


def export_pascal_voc_xml(
    docs_or_dir: Union[List[PageDocument], str],
    output_voc_dir: str,
) -> List[str]:
    """
    Exports a Pascal VOC XML annotation file (`<output_voc_dir>/<page_id>.xml`) for each `PageDocument`,
    emitting `<object>` elements with `<name>`, `<bndbox>` (`xmin`, `ymin`, `xmax`, `ymax`), and metadata attributes
    for layout regions, visual marks, table cells, and key-value fields.
    """
    docs = _load_docs_from_input(docs_or_dir)
    os.makedirs(output_voc_dir, exist_ok=True)
    xml_paths: List[str] = []

    for doc in docs:
        w_img = max(1, int(doc.image.width))
        h_img = max(1, int(doc.image.height))

        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = doc.page_id
        ET.SubElement(root, "filename").text = doc.image.file
        ET.SubElement(root, "page_id").text = doc.page_id
        ET.SubElement(root, "doc_type").text = doc.meta.doc_type

        src = ET.SubElement(root, "source")
        ET.SubElement(src, "database").text = "Karmyug-DocQA-KVE-0.1"
        ET.SubElement(src, "family").text = doc.meta.family
        ET.SubElement(src, "pii").text = doc.meta.pii

        sz = ET.SubElement(root, "size")
        ET.SubElement(sz, "width").text = str(w_img)
        ET.SubElement(sz, "height").text = str(h_img)
        ET.SubElement(sz, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"

        def _append_voc_object(name: str, poly: List[List[int]], extra_tags: Optional[Dict[str, str]] = None):
            if not poly or len(poly) != 4:
                return
            xs = [max(0, min(w_img, int(round(p[0])))) for p in poly[:4]]
            ys = [max(0, min(h_img, int(round(p[1])))) for p in poly[:4]]
            xmin, xmax = min(xs), max(min(xs) + 1, max(xs))
            ymin, ymax = min(ys), max(min(ys) + 1, max(ys))

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            if extra_tags:
                attrs = ET.SubElement(obj, "attributes")
                for k_attr, v_attr in extra_tags.items():
                    if v_attr is not None:
                        ET.SubElement(attrs, k_attr).text = str(v_attr)
            bb = ET.SubElement(obj, "bndbox")
            ET.SubElement(bb, "xmin").text = str(xmin)
            ET.SubElement(bb, "ymin").text = str(ymin)
            ET.SubElement(bb, "xmax").text = str(xmax)
            ET.SubElement(bb, "ymax").text = str(ymax)

        for reg in doc.regions:
            _append_voc_object(
                reg.type,
                reg.poly,
                {"layer": "region", "id": reg.id, "order": str(reg.order) if reg.order is not None else ""},
            )

        for idx_m, mk in enumerate(doc.marks, start=1):
            _append_voc_object(
                mk.type,
                mk.poly,
                {"layer": "mark", "id": f"m{idx_m}", "over_text": str(mk.over_text).lower()},
            )

        for fld in doc.fields:
            _append_voc_object(
                f"kv:{fld.key}",
                fld.value_poly,
                {"layer": "kv_field", "key": fld.key, "value": str(fld.value or ""), "state": fld.state},
            )

        raw_xml = ET.tostring(root, encoding="utf-8")
        pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
        out_xml = os.path.join(output_voc_dir, f"{doc.page_id}.xml")
        with open(out_xml, "w", encoding="utf-8") as f:
            f.write(pretty_xml)
        xml_paths.append(out_xml)

    return xml_paths
