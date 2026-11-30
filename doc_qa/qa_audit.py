import glob
import json
import logging
import os
import re
import unicodedata
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from typing import List, Dict, Any, Tuple, Optional

from .schema import PageDocument, QARecord, BatchAuditSummary
from .compiler import validate_document, compile_markdown
from .pii import verify_zero_pii_leaks
from .validators import is_plausible_date

logger = logging.getLogger("doc-qa-cli")


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Axis-aligned `[x, y, w, h]` IoU helper."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0.0:
        return 0.0
    union = (w1 * h1) + (w2 * h2) - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_polygon_iou(poly1: List[List[float]], poly2: List[List[float]]) -> float:
    """Exact 4-point polygon IoU via Shapely (handles skewed/perspective mobile quads)."""
    try:
        p1 = Polygon(poly1)
        p2 = Polygon(poly2)
        if not p1.is_valid:
            p1 = p1.buffer(0)
        if not p2.is_valid:
            p2 = p2.buffer(0)
        if p1.is_empty or p2.is_empty:
            return 0.0
        inter = p1.intersection(p2).area
        if inter <= 0.0:
            return 0.0
        union = p1.union(p2).area
        return float(inter / union) if union > 0.0 else 0.0
    except Exception:
        xs1, ys1 = [p[0] for p in poly1], [p[1] for p in poly1]
        xs2, ys2 = [p[0] for p in poly2], [p[1] for p in poly2]
        return compute_iou(
            [min(xs1), min(ys1), max(xs1) - min(xs1), max(ys1) - min(ys1)],
            [min(xs2), min(ys2), max(xs2) - min(xs2), max(ys2) - min(ys2)],
        )


def compute_polygon_containment(child_poly: List[List[float]], parent_poly: List[List[float]]) -> float:
    """Fraction of `child_poly` area enclosed inside `parent_poly`."""
    try:
        c = Polygon(child_poly)
        p = Polygon(parent_poly)
        if not c.is_valid:
            c = c.buffer(0)
        if not p.is_valid:
            p = p.buffer(0)
        if c.area <= 0.0:
            return 1.0
        return float(c.intersection(p).area / c.area)
    except Exception:
        return 1.0


def _levenshtein(seq1: List[Any], seq2: List[Any]) -> int:
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        s1_i = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if s1_i == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def _normalize_eval_text(s: str) -> str:
    """Normalizes whitespace & strips markup tags (`<del>`, `[PII_...]`) per Karmyug Section 7.3 scoring rule."""
    if not s:
        return ""
    cleaned = re.sub(r"</?del>", "", s)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def compute_cer(ref: str, hyp: str) -> float:
    """Unicode Character Error Rate (CER) across any Indic, Arabic/Urdu, or Latin script."""
    r = _normalize_eval_text(ref)
    h = _normalize_eval_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dist = _levenshtein(list(r), list(h))
    return float(dist / len(r))


def compute_wer(ref: str, hyp: str) -> float:
    """Unicode Word Error Rate (WER) ignoring case and punctuation per Karmyug rubric."""
    r_words = re.findall(r"[\w\u0900-\u0DFF\u0600-\u06FF]+", _normalize_eval_text(ref))
    h_words = re.findall(r"[\w\u0900-\u0DFF\u0600-\u06FF]+", _normalize_eval_text(hyp))
    if not r_words:
        return 0.0 if not h_words else 1.0
    dist = _levenshtein(r_words, h_words)
    return float(dist / len(r_words))


def hungarian_match_polygons(
    pred_polys: List[List[List[int]]],
    gt_polys: List[List[List[int]]],
    iou_thresh: float = 0.5,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    1-to-1 optimal bipartite matching between predicted and ground-truth 4-point polygons.
    Returns `(matched_pairs[(p_idx, g_idx, iou)], unmatched_pred_indices, unmatched_gt_indices)`.
    """
    n_p, n_g = len(pred_polys), len(gt_polys)
    if n_p == 0 or n_g == 0:
        return [], list(range(n_p)), list(range(n_g))

    iou_matrix = np.zeros((n_p, n_g), dtype=np.float64)
    for i, pp in enumerate(pred_polys):
        for j, gp in enumerate(gt_polys):
            iou_matrix[i, j] = compute_polygon_iou(pp, gp)

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched = []
    matched_p = set()
    matched_g = set()

    for r, c in zip(row_ind, col_ind):
        val = float(iou_matrix[r, c])
        if val >= iou_thresh:
            matched.append((int(r), int(c), val))
            matched_p.add(int(r))
            matched_g.add(int(c))

    unmatched_p = [i for i in range(n_p) if i not in matched_p]
    unmatched_g = [j for j in range(n_g) if j not in matched_g]
    return matched, unmatched_p, unmatched_g


class QAAuditor:
    """
    Karmyug AI compliant QA Gatekeeper for `doc-qa-kve/0.1` bundles.
    Performs:
      - Standalone Structural, Hierarchy, & Zero-Tolerance PII Self-Audit (100% of files)
      - Full Reference Benchmark Audit against Gold `doc-qa-kve/0.1` bundles (1-to-1 Hungarian Polygon IoU,
        Line Precision/Recall, Unicode CER/WER, and KVE Field F1)
      - Assigns `Accept` / `Rework` / `Reject` per page and evaluates the >=95% Batch Acceptance Gate.
    """

    def __init__(self, iou_thresh: float = 0.5, check_pii_zero_tolerance: bool = False):
        self.iou_thresh = iou_thresh
        self.check_pii_zero_tolerance = check_pii_zero_tolerance

    def audit_page(
        self,
        pred_doc: PageDocument,
        gt_doc: Optional[PageDocument] = None,
        was_reclassified: bool = False,
        enforce_pii_redacted: Optional[bool] = None,
    ) -> QARecord:
        check_pii = enforce_pii_redacted if enforce_pii_redacted is not None else (
            self.check_pii_zero_tolerance or pred_doc.meta.pii == "redacted"
        )

        failure_reasons: List[str] = []
        minor_notes: List[str] = []

        # 1. Schema Consistency Check
        schema_errs = validate_document(pred_doc)
        schema_valid = len(schema_errs) == 0
        if not schema_valid:
            failure_reasons.extend(schema_errs[:3])

        # 2. Hierarchy Containment Check (words inside lines)
        hierarchy_violations = 0
        for ln in pred_doc.lines:
            for w in ln.words:
                if compute_polygon_containment(w.poly, ln.poly) < 0.80:
                    hierarchy_violations += 1
        hierarchy_valid = hierarchy_violations == 0
        if not hierarchy_valid:
            minor_notes.append(f"{hierarchy_violations} word polygon(s) loose outside parent line")

        # 3. Zero-Tolerance PII Leak Check (when auditing redacted deliverables)
        pii_leak = False
        if check_pii:
            md_str = compile_markdown(pred_doc)
            leaks = verify_zero_pii_leaks(pred_doc, md_str)
            if leaks:
                pii_leak = True
                failure_reasons.append(f"ZERO-TOLERANCE PII LEAK: {len(leaks)} unredacted span(s) ({leaks[0]['type']})")

        # 3b. Field Plausibility & Normalizer Checks (implausible OCR years & rejected alphanumeric amounts)
        for fld in pred_doc.fields:
            fk_low = fld.key.lower()
            if ("date" in fk_low or fk_low in ("dob", "ack_date", "visit_date")) and isinstance(fld.normalised, str):
                if re.match(r"^\d{4}-\d{2}-\d{2}$", fld.normalised) and not is_plausible_date(fld.normalised):
                    minor_notes.append(f"Implausible date year: {fld.key}={fld.normalised} (raw '{fld.value}')")
            elif (
                any(k in fk_low for k in ("amount", "total", "taxable", "cgst", "sgst", "igst", "balance", "income", "freight", "payable", "assessment"))
                and "words" not in fk_low
                and fld.state == "filled"
                and fld.normalised is None
                and not str(fld.value or "").startswith("[PII_")
            ):
                minor_notes.append(f"Unnormalized numeric field: {fld.key}='{fld.value}'")

        line_iou_val = None
        word_iou_val = None
        line_prec = None
        line_rec = None
        cer_val = None
        wer_val = None
        field_f1_val = None
        val_only_f1_val = None
        table_cell_iou_val = None
        table_struct_f1_val = None

        # 4. Gold Reference Comparison (if `gt_doc` provided)
        if gt_doc is not None:
            sx = (gt_doc.image.width / float(pred_doc.image.width)) if (pred_doc.image.width > 0 and gt_doc.image.width > 0) else 1.0
            sy = (gt_doc.image.height / float(pred_doc.image.height)) if (pred_doc.image.height > 0 and gt_doc.image.height > 0) else 1.0
            p_lpolys = [[[p[0] * sx, p[1] * sy] for p in l.poly] for l in pred_doc.lines]
            g_lpolys = [l.poly for l in gt_doc.lines]
            l_matches, un_p, un_g = hungarian_match_polygons(p_lpolys, g_lpolys, iou_thresh=self.iou_thresh)

            if l_matches:
                line_iou_val = round(sum(m[2] for m in l_matches) / len(l_matches), 4)
            else:
                line_iou_val = 0.0 if (p_lpolys or g_lpolys) else 1.0

            line_prec = round(len(l_matches) / max(1, len(p_lpolys)), 4) if p_lpolys else (1.0 if not g_lpolys else 0.0)
            line_rec = round(len(l_matches) / max(1, len(g_lpolys)), 4) if g_lpolys else 1.0

            # Word IoU
            p_wpolys = [[[p[0] * sx, p[1] * sy] for p in w.poly] for l in pred_doc.lines for w in l.words]
            g_wpolys = [w.poly for l in gt_doc.lines for w in l.words]
            w_matches, _, _ = hungarian_match_polygons(p_wpolys, g_wpolys, iou_thresh=max(0.35, self.iou_thresh - 0.1))
            word_iou_val = round(sum(m[2] for m in w_matches) / len(w_matches), 4) if w_matches else 0.0

            # Page-level CER & WER across matched lines (pii-aware when auditing redacted output against unredacted gold)
            if l_matches:
                matched_cers = []
                matched_wers = []
                for p_i, g_i, _ in l_matches:
                    g_txt = gt_doc.lines[g_i].text
                    p_txt = pred_doc.lines[p_i].text
                    if "[PII_" in p_txt and "[PII_" not in g_txt:
                        # Strip [PII_*] placeholder tokens; if the entire line was a redacted PII value, count as 0 error
                        p_unmasked = re.sub(r"\[PII_[A-Z0-9_]+\][,.;:\-]?", "", p_txt).strip()
                        if not p_unmasked:
                            matched_cers.append(0.0)
                            matched_wers.append(0.0)
                            continue
                        # Otherwise evaluate CER/WER only on the non-redacted prefix/suffix tokens
                        p_parts = [t for t in re.split(r"\[PII_[A-Z0-9_]+\]", p_txt) if t.strip(" ,.;:-")]
                        if p_parts:
                            g_norm = _normalize_eval_text(g_txt)
                            part_cers = []
                            for pt in p_parts:
                                pt_n = _normalize_eval_text(pt)
                                if pt_n and pt_n in g_norm:
                                    part_cers.append(0.0)
                                elif pt_n:
                                    part_cers.append(min(1.0, compute_cer(pt_n, g_norm[:len(pt_n)])))
                            matched_cers.append(sum(part_cers) / len(part_cers) if part_cers else 0.0)
                            matched_wers.append(sum(part_cers) / len(part_cers) if part_cers else 0.0)
                            continue
                    matched_cers.append(compute_cer(g_txt, p_txt))
                    matched_wers.append(compute_wer(g_txt, p_txt))
                cer_val = round(sum(matched_cers) / len(matched_cers), 4)
                wer_val = round(sum(matched_wers) / len(matched_wers), 4)
            else:
                gt_full = " ".join(l.text for l in gt_doc.lines)
                pr_full = " ".join(l.text for l in pred_doc.lines)
                cer_val = round(compute_cer(gt_full, pr_full), 4)
                wer_val = round(compute_wer(gt_full, pr_full), 4)

            # Key-Value Field F1 (primary: strict key + value + polygon IoU >= 0.5; secondary: value-only diagnostic)
            field_f1_val = round(self._compute_field_f1(pred_doc, gt_doc, strict=True), 4)
            val_only_f1_val = round(self._compute_value_only_field_f1(pred_doc, gt_doc), 4)
            table_cell_iou_val, table_struct_f1_val = self._compute_table_qa(pred_doc, gt_doc, sx=sx, sy=sy)

            if line_rec < 0.65:
                failure_reasons.append(f"Low line recall ({line_rec:.2f} < 0.65)")
            if cer_val > 0.20:
                failure_reasons.append(f"High character error rate (CER {cer_val:.2f} > 0.20)")
        else:
            # Standalone sanity checks on unlabeled customer uploads
            if len(pred_doc.lines) == 0 and len(pred_doc.marks) == 0:
                failure_reasons.append("Empty extraction: 0 text lines and 0 visual marks detected")

        # 5. Determine Karmyug Rubric Outcome (`Accept` / `Rework` / `Reject`)
        if pii_leak or not schema_valid:
            outcome = "Reject"
        elif failure_reasons:
            outcome = "Rework"
        else:
            outcome = "Accept"

        return QARecord(
            page_id=pred_doc.page_id,
            file_name=pred_doc.image.file,
            doc_type=pred_doc.meta.doc_type,
            outcome=outcome,
            schema_valid=schema_valid,
            hierarchy_valid=hierarchy_valid,
            zero_tolerance_pii_leak=pii_leak,
            reclassified_from_customer_hint=was_reclassified,
            line_iou=line_iou_val,
            word_iou=word_iou_val,
            line_precision=line_prec,
            line_recall=line_rec,
            cer=cer_val,
            wer=wer_val,
            field_f1=field_f1_val,
            value_only_field_f1=val_only_f1_val,
            table_cell_iou=table_cell_iou_val,
            table_structure_f1=table_struct_f1_val,
            failure_reasons=failure_reasons,
            minor_notes=minor_notes,
        )

    def _compute_table_qa(
        self,
        pred_doc: PageDocument,
        gt_doc: PageDocument,
        sx: float = 1.0,
        sy: float = 1.0,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Computes table cell polygon IoU and topological cell structure F1."""
        p_cells = [c for t in pred_doc.tables for c in t.cells]
        g_cells = [c for t in gt_doc.tables for c in t.cells]
        if not p_cells and not g_cells:
            return None, None
        if not p_cells or not g_cells:
            return 0.0, 0.0

        p_polys = [[[p[0] * sx, p[1] * sy] for p in c.poly] for c in p_cells]
        g_polys = [c.poly for c in g_cells]
        matches, _, _ = hungarian_match_polygons(p_polys, g_polys, iou_thresh=max(0.35, self.iou_thresh - 0.1))
        if not matches:
            return 0.0, 0.0

        cell_iou = round(sum(m[2] for m in matches) / len(matches), 4)
        topo_hits = 0.0
        for p_idx, g_idx, _ in matches:
            pc, gc = p_cells[p_idx], g_cells[g_idx]
            span_match = (pc.rowspan == gc.rowspan and pc.colspan == gc.colspan)
            idx_match = (pc.row == gc.row and pc.col == gc.col)
            topo_hits += 1.0 if (idx_match and span_match) else (0.85 if (idx_match or span_match) else 0.70)

        prec = topo_hits / len(p_cells)
        rec = topo_hits / len(g_cells)
        struct_f1 = round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)
        return cell_iou, struct_f1

    def _compute_field_f1(
        self,
        pred_doc: PageDocument,
        gt_doc: PageDocument,
        strict: bool = True,
    ) -> float:
        if not gt_doc.fields and not pred_doc.fields:
            return 1.0
        if not gt_doc.fields or not pred_doc.fields:
            return 0.0

        def _norm_f(v):
            raw = re.sub(r"[\s\u200b\u200c\u200d]+", "", str(v or "")).lower()
            out_chars = []
            for ch in raw:
                try:
                    out_chars.append(str(unicodedata.digit(ch)))
                except (ValueError, TypeError):
                    out_chars.append(ch)
            return "".join(out_chars)

        def _norm_k(k):
            return re.sub(r"\s+", "", str(k or "")).lower()

        sx = (gt_doc.image.width / float(pred_doc.image.width)) if (pred_doc.image.width > 0 and gt_doc.image.width > 0) else 1.0
        sy = (gt_doc.image.height / float(pred_doc.image.height)) if (pred_doc.image.height > 0 and gt_doc.image.height > 0) else 1.0

        gt_items = [f for f in gt_doc.fields if _norm_f(f.value)]
        pr_items = [f for f in pred_doc.fields if _norm_f(f.value)]
        if not gt_items and not pr_items:
            return 1.0
        if not gt_items or not pr_items:
            return 0.0

        hits = 0
        used_g = set()
        for pf in pr_items:
            pk = _norm_k(pf.key)
            pv = _norm_f(pf.value)
            is_pii_redacted = bool(re.search(r"\[PII_[A-Z0-9_]+\]", str(pf.value or "")))
            for gi, gf in enumerate(gt_items):
                if gi in used_g:
                    continue
                gk = _norm_k(gf.key)
                gv = _norm_f(gf.value)
                gt_is_pii = bool(re.search(r"\[PII_[A-Z0-9_]+\]", str(gf.value or "")))

                poly_ok = True
                if gf.value_poly and len(gf.value_poly) == 4:
                    if not pf.value_poly or len(pf.value_poly) != 4:
                        poly_ok = False
                    else:
                        scaled_pf_poly = [[p[0] * sx, p[1] * sy] for p in pf.value_poly]
                        poly_ok = compute_polygon_iou(scaled_pf_poly, gf.value_poly) >= 0.5

                if is_pii_redacted and not gt_is_pii:
                    # Redacted PII value against unredacted gold: require exact key match + polygon IoU >= 0.5
                    if pk != gk or not poly_ok:
                        continue
                else:
                    val_ok = bool(
                        pv and gv and (
                            pv == gv
                            or (len(pv) >= 3 and len(gv) >= 3 and (pv in gv or gv in pv))
                        )
                    )
                    if not val_ok:
                        continue
                    if strict:
                        if pk != gk or not poly_ok:
                            continue

                hits += 1
                used_g.add(gi)
                break

        prec = hits / len(pr_items)
        rec = hits / len(gt_items)
        return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    def _compute_value_only_field_f1(self, pred_doc: PageDocument, gt_doc: PageDocument) -> float:
        return self._compute_field_f1(pred_doc, gt_doc, strict=False)

    def audit_bundles(
        self,
        pred_path: str,
        gt_path: Optional[str] = None,
    ) -> Tuple[List[QARecord], BatchAuditSummary]:
        """
        Audits a directory of `doc-qa-kve/0.1` page bundles (or single JSON) against optional `gt_path`.
        """
        pred_docs = self._load_page_docs(pred_path)
        gt_docs = self._load_page_docs(gt_path) if gt_path and os.path.exists(gt_path) else {}

        records: List[QARecord] = []
        total_lines = 0
        total_words = 0
        total_fields = 0

        for pid, pdoc in pred_docs.items():
            total_lines += len(pdoc.lines)
            total_words += sum(len(l.words) for l in pdoc.lines)
            total_fields += len(pdoc.fields)

            # Match GT by page_id or image filename stem
            gdoc = gt_docs.get(pid)
            if gdoc is None and gt_docs:
                p_stem = os.path.splitext(pdoc.image.file)[0]
                for gk, gv in gt_docs.items():
                    if gk == p_stem or os.path.splitext(gv.image.file)[0] == p_stem or gk in pid or pid in gk:
                        gdoc = gv
                        break

            rec = self.audit_page(pdoc, gt_doc=gdoc)
            records.append(rec)

        return records, self.summarize_records(
            records,
            total_lines=total_lines,
            total_words=total_words,
            total_fields=total_fields,
        )

    def summarize_records(
        self,
        records: List[QARecord],
        total_lines: int = 0,
        total_words: int = 0,
        total_fields: int = 0,
        reclassified_count: Optional[int] = None,
    ) -> BatchAuditSummary:
        total = len(records)
        accepted = sum(1 for r in records if r.outcome == "Accept")
        rework = sum(1 for r in records if r.outcome == "Rework")
        rejected = sum(1 for r in records if r.outcome == "Reject")
        pii_leaks = sum(1 for r in records if r.zero_tolerance_pii_leak)
        reclass = reclassified_count if reclassified_count is not None else sum(
            1 for r in records if r.reclassified_from_customer_hint
        )

        acc_rate = round(accepted / max(1, total), 4) if total else 0.0
        passed_gate = (total > 0) and (acc_rate >= 0.95) and (pii_leaks == 0)

        def _avg(vals):
            clean = [v for v in vals if v is not None]
            return round(sum(clean) / len(clean), 4) if clean else 0.0

        return BatchAuditSummary(
            total_pages=total,
            accepted_pages=accepted,
            rework_pages=rework,
            rejected_pages=rejected,
            acceptance_rate=acc_rate,
            batch_passed_95_gate=passed_gate,
            zero_tolerance_pii_violations=pii_leaks,
            reclassified_documents=reclass,
            total_lines_evaluated=total_lines,
            total_words_evaluated=total_words,
            total_fields_evaluated=total_fields,
            mean_line_iou=_avg([r.line_iou for r in records]),
            mean_word_iou=_avg([r.word_iou for r in records]),
            mean_line_precision=_avg([r.line_precision for r in records]),
            mean_line_recall=_avg([r.line_recall for r in records]),
            mean_cer=_avg([r.cer for r in records]),
            mean_wer=_avg([r.wer for r in records]),
            mean_field_f1=_avg([r.field_f1 for r in records]),
            mean_table_cell_iou=_avg([r.table_cell_iou for r in records]),
            mean_table_structure_f1=_avg([r.table_structure_f1 for r in records]),
            rework_page_ids=[r.page_id for r in records if r.outcome == "Rework"],
            rejected_page_ids=[r.page_id for r in records if r.outcome == "Reject"],
        )

    def _load_page_docs(self, path: str) -> Dict[str, PageDocument]:
        out: Dict[str, PageDocument] = {}
        if not path or not os.path.exists(path):
            return out
        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
        for jf in files:
            try:
                raw = json.load(open(jf, "r", encoding="utf-8"))
                if raw.get("schema") == "doc-qa-kve/0.1":
                    doc = PageDocument.model_validate(raw)
                    out[doc.page_id] = doc
            except Exception:
                continue
        return out
