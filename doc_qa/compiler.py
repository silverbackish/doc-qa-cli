import csv
import json
import os
from typing import List, Dict, Any, Tuple
from .schema import PageDocument, FileMappingRecord
from .exporters import export_coco_json, export_pascal_voc_xml


def compile_markdown(doc: PageDocument) -> str:
    """
    Deterministically compiles a PageDocument into reading-order Markdown:
    - Regions sorted by reading `order` (visual mark regions with order=None omitted)
    - `title` -> `# <first line>` (+ subsequent lines)
    - `formula` -> `$$ <latex> $$`
    - `table` -> HTML `<table>` preserving `header`, `rowspan`, and `colspan`
    - `paragraph` -> space-joined lines
    - `header`, `form_field`, `footer`, `margin_note`, `page_number`, `caption`, `list` -> newline-joined lines
    - Strikethroughs `<del>...</del>` preserved verbatim
    """
    line_map: Dict[str, str] = {l.id: l.text for l in doc.lines}
    table_by_region: Dict[str, Any] = {t.region: t for t in doc.tables}

    ordered_regions = [r for r in doc.regions if r.order is not None]
    ordered_regions.sort(key=lambda r: r.order if r.order is not None else 999999)

    blocks: List[str] = []

    for reg in ordered_regions:
        rtype = reg.type

        if rtype == "formula":
            if reg.latex:
                blocks.append(f"$$ {reg.latex.strip()} $$")
            elif reg.lines:
                txt = " ".join(line_map.get(lid, "") for lid in reg.lines if lid in line_map).strip()
                if txt:
                    blocks.append(f"$$ {txt} $$")
            continue

        if rtype == "table" and reg.id in table_by_region:
            tbl = table_by_region[reg.id]
            html_lines = ["<table>"]
            cells_by_row: Dict[int, List[Any]] = {}
            for cell in tbl.cells:
                cells_by_row.setdefault(cell.row, []).append(cell)

            for r_idx in range(tbl.n_rows):
                row_cells = sorted(cells_by_row.get(r_idx, []), key=lambda c: c.col)
                if not row_cells:
                    continue
                tr_parts = ["<tr>"]
                for cell in row_cells:
                    tag = "th" if cell.header else "td"
                    attrs = ""
                    if cell.colspan > 1:
                        attrs += f' colspan="{cell.colspan}"'
                    if cell.rowspan > 1:
                        attrs += f' rowspan="{cell.rowspan}"'
                    cell_text = _join_wrapped_lines([line_map.get(lid, "") for lid in cell.lines if lid in line_map])
                    tr_parts.append(f"<{tag}{attrs}>{cell_text}</{tag}>")
                tr_parts.append("</tr>")
                html_lines.append("".join(tr_parts))

            html_lines.append("</table>")
            blocks.append("\n".join(html_lines))
            continue

        reg_texts = [line_map[lid].strip() for lid in reg.lines if lid in line_map and line_map[lid].strip()]
        if not reg_texts:
            continue

        if rtype == "title":
            first = f"# {reg_texts[0]}"
            if len(reg_texts) > 1:
                blocks.append(first + "\n" + "\n".join(reg_texts[1:]))
            else:
                blocks.append(first)
        elif rtype == "paragraph":
            blocks.append(_join_wrapped_lines(reg_texts))
        else:
            blocks.append("\n".join(reg_texts))

    return "\n\n".join(blocks).strip() + ("\n" if blocks else "")


def _join_wrapped_lines(lines: List[str]) -> str:
    """Joins wrapped paragraph/cell lines cleanly, handling hyphenated line breaks."""
    if not lines:
        return ""
    out = lines[0]
    for nxt in lines[1:]:
        if not nxt:
            continue
        if out.endswith("-") and nxt and nxt[0].islower():
            out = out + nxt
        else:
            out = out + " " + nxt
    return out.strip()


def validate_document(doc: PageDocument) -> List[str]:
    """
    Runs strict internal consistency checks on a PageDocument (`doc-qa-kve/0.1`).
    Returns a list of error strings (empty list if 100% compliant).
    """
    errors: List[str] = []

    if doc.schema_version != "doc-qa-kve/0.1":
        errors.append(f"Invalid schema version: {doc.schema_version}")

    if doc.image.width <= 0 or doc.image.height <= 0:
        errors.append(f"Invalid image dimensions: {doc.image.width}x{doc.image.height}")

    line_ids = set()
    word_ids = set()

    for line in doc.lines:
        if line.id in line_ids:
            errors.append(f"Duplicate line id: {line.id}")
        line_ids.add(line.id)
        if not _is_valid_poly(line.poly):
            errors.append(f"Line {line.id} has invalid 4-point polygon")
        for w in line.words:
            if w.id in word_ids:
                errors.append(f"Duplicate word id: {w.id}")
            word_ids.add(w.id)
            if not _is_valid_poly(w.poly):
                errors.append(f"Word {w.id} has invalid 4-point polygon")

    region_ids = set()
    orders = []
    for reg in doc.regions:
        if reg.id in region_ids:
            errors.append(f"Duplicate region id: {reg.id}")
        region_ids.add(reg.id)
        if not _is_valid_poly(reg.poly):
            errors.append(f"Region {reg.id} has invalid 4-point polygon")
        for lid in reg.lines:
            if lid not in line_ids:
                errors.append(f"Region {reg.id} references unknown line id {lid}")
        if reg.order is not None:
            orders.append(reg.order)

    if len(orders) != len(set(orders)):
        errors.append("Duplicate reading order integers across regions")

    for tbl in doc.tables:
        if tbl.region not in region_ids:
            errors.append(f"Table {tbl.id} references unknown region {tbl.region}")
        for cell in tbl.cells:
            if cell.row < 0 or cell.row >= tbl.n_rows or cell.col < 0 or cell.col >= tbl.n_cols:
                errors.append(f"Table {tbl.id} cell ({cell.row},{cell.col}) out of bounds ({tbl.n_rows}x{tbl.n_cols})")
            if not _is_valid_poly(cell.poly):
                errors.append(f"Table {tbl.id} cell ({cell.row},{cell.col}) has invalid polygon")
            for lid in cell.lines:
                if lid not in line_ids:
                    errors.append(f"Table {tbl.id} cell references unknown line {lid}")

    for fld in doc.fields:
        if not _is_valid_poly(fld.value_poly):
            errors.append(f"Field '{fld.key}' has invalid value_poly")
        for lid in fld.key_lines:
            if lid not in line_ids:
                errors.append(f"Field '{fld.key}' key_lines references unknown line {lid}")
        for lid in fld.value_lines:
            if lid not in line_ids:
                errors.append(f"Field '{fld.key}' value_lines references unknown line {lid}")

    for mk in doc.marks:
        if not _is_valid_poly(mk.poly):
            errors.append(f"Mark '{mk.type}' has invalid 4-point polygon")

    return errors


def _is_valid_poly(poly: Any) -> bool:
    if not isinstance(poly, list) or len(poly) != 4:
        return False
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return False
        if not isinstance(pt[0], (int, float)) or not isinstance(pt[1], (int, float)):
            return False
    return True


def save_page_bundle(
    doc: PageDocument,
    source_image_BytesOrArray,
    bundle_root_dir: str,
    image_ext: str = ".jpg",
) -> Dict[str, str]:
    """
    Writes the complete 3-file deliverable bundle + page image into `<bundle_root_dir>/<page_id>/`:
      - `<page_id><ext>`
      - `<page_id>.json`
      - `<page_id>.md`
      - `<page_id>_overlay.png`
    """
    import cv2
    from .visualize import render_overlay

    page_dir = os.path.join(bundle_root_dir, doc.page_id)
    os.makedirs(page_dir, exist_ok=True)

    img_filename = f"{doc.page_id}{image_ext}"
    doc.image.file = img_filename

    img_out_path = os.path.join(page_dir, img_filename)
    cv2.imwrite(img_out_path, source_image_BytesOrArray)

    json_out_path = os.path.join(page_dir, f"{doc.page_id}.json")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(doc.to_doc_dict(), f, ensure_ascii=False, indent=1)

    md_out_path = os.path.join(page_dir, f"{doc.page_id}.md")
    md_text = compile_markdown(doc)
    with open(md_out_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    overlay_out_path = os.path.join(page_dir, f"{doc.page_id}_overlay.png")
    render_overlay(source_image_BytesOrArray, doc, overlay_out_path)

    return {
        "page_dir": page_dir,
        "image": img_out_path,
        "json": json_out_path,
        "md": md_out_path,
        "overlay": overlay_out_path,
    }


def write_manifest_csv(docs: List[PageDocument], output_csv_path: str) -> str:
    """
    Writes `manifest.csv` matching the exact 18-column specification for `doc-qa-kve/0.1` batches.
    """
    fieldnames = [
        "page_id",
        "family",
        "doc_type",
        "languages",
        "scripts",
        "state",
        "era",
        "print_tech",
        "capture",
        "unit",
        "density",
        "lines",
        "words",
        "regions",
        "tables",
        "fields",
        "marks",
        "image",
    ]
    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for doc in docs:
            total_words = sum(len(l.words) for l in doc.lines)
            writer.writerow({
                "page_id": doc.page_id,
                "family": doc.meta.family,
                "doc_type": doc.meta.doc_type,
                "languages": " ".join(doc.meta.languages),
                "scripts": " ".join(doc.meta.scripts),
                "state": doc.meta.state or "NA",
                "era": doc.meta.era,
                "print_tech": " ".join(doc.meta.print_tech),
                "capture": doc.meta.capture,
                "unit": doc.meta.unit,
                "density": doc.meta.density,
                "lines": len(doc.lines),
                "words": total_words,
                "regions": len(doc.regions),
                "tables": len(doc.tables),
                "fields": len(doc.fields),
                "marks": len(doc.marks),
                "image": f"{doc.page_id}/{doc.image.file}",
            })
    return output_csv_path


def write_file_mapping_csv(mappings: List[FileMappingRecord], output_csv_path: str) -> str:
    """
    Writes Karmyug D7 compliant `file_mapping.csv` mapping customer-submitted filenames/hints
    to standardized `page_id`s and verified document classifications.
    """
    fieldnames = [
        "original_file",
        "submitted_hint",
        "page_id",
        "verified_family",
        "verified_doc_type",
        "languages",
        "scripts",
        "unit",
        "was_reclassified",
        "confidence",
        "classification_reason",
    ]
    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in mappings:
            writer.writerow({
                "original_file": m.original_file,
                "submitted_hint": m.submitted_hint or "",
                "page_id": m.page_id,
                "verified_family": m.verified_family,
                "verified_doc_type": m.verified_doc_type,
                "languages": " ".join(m.languages),
                "scripts": " ".join(m.scripts),
                "unit": m.unit,
                "was_reclassified": m.was_reclassified,
                "confidence": f"{m.confidence:.3f}",
                "classification_reason": m.classification_reason,
            })
    return output_csv_path
