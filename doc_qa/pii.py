import copy
import re
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

from .schema import PageDocument, PIISpanRecord
from .validators import INDIC_AND_ARABIC_DIGIT_MAP, luhn_validate, verhoeff_validate

# Sensitive KVE field keys mapped to canonical PII redaction tags
SENSITIVE_FIELD_KEY_MAP: Dict[str, str] = {
    "name": "PII_PERSON_NAME",
    "full_name": "PII_PERSON_NAME",
    "holder_name": "PII_PERSON_NAME",
    "applicant_name": "PII_PERSON_NAME",
    "name_hindi": "PII_PERSON_NAME",
    "person_name": "PII_PERSON_NAME",
    "patient_name": "PII_PERSON_NAME",
    "father_name": "PII_PERSON_NAME",
    "father_husband_name": "PII_PERSON_NAME",
    "father_or_spouse_name": "PII_PERSON_NAME",
    "parent_spouse_name": "PII_PERSON_NAME",
    "nominee_name": "PII_PERSON_NAME",
    "account_holder": "PII_PERSON_NAME",
    "payee_name": "PII_PERSON_NAME",
    "employee_name": "PII_PERSON_NAME",
    "taxpayer_name": "PII_PERSON_NAME",
    "consumer_name": "PII_PERSON_NAME",
    "owner": "PII_PERSON_NAME",
    "owners": "PII_PERSON_NAME",
    "plaintiff": "PII_PERSON_NAME",
    "defendant": "PII_PERSON_NAME",
    "pan": "PII_PAN",
    "aadhaar": "PII_AADHAAR",
    "id_number": "PII_GOV_ID",
    "passport_no": "PII_PASSPORT",
    "ssn": "PII_SSN",
    "supplier_gstin": "PII_TAX_ID",
    "buyer_gstin": "PII_TAX_ID",
    "gstin": "PII_TAX_ID",
    "mobile": "PII_PHONE",
    "phone": "PII_PHONE",
    "phone_number": "PII_PHONE",
    "email": "PII_EMAIL",
    "address": "PII_ADDRESS",
    "supplier_address": "PII_ADDRESS",
    "buyer_address": "PII_ADDRESS",
    "account_no": "PII_ACCOUNT_NO",
    "account_or_id_number": "PII_ACCOUNT_NO",
    "ifsc": "PII_IFSC",
    "micr": "PII_MICR",
    "uan": "PII_GOV_ID",
    "uhid": "PII_MEDICAL_ID",
    "ipd_no": "PII_MEDICAL_ID",
    "roll_no": "PII_STUDENT_ID",
    "dob": "PII_DOB",
    "vehicle_no": "PII_VEHICLE_NO",
}


def detect_pii(text: str) -> List[Dict[str, Any]]:
    """
    Multi-script PII detector supporting Latin, Devanagari, Bengali, Tamil, Telugu, and Urdu/Arabic numerals & prefixes.
    Uses 1:1 Unicode digit normalization so character offsets `(start, end)` map directly onto original `text`.
    """
    if not text or not text.strip():
        return []

    # Temporarily replace already-redacted `[PII_...]` or `[REDACTED_...]` tokens with '#' sentinel so label regexes cannot jump across them
    masked_probe = re.sub(
        r"\[(?:PII|REDACTED)_[A-Z0-9_]+\]",
        lambda m: "#" * len(m.group(0)),
        text,
    )
    # 1:1 length-preserving numeral translation for Indic & Arabic-Indic digits
    norm_probe = masked_probe.translate(INDIC_AND_ARABIC_DIGIT_MAP)

    raw_spans: List[Dict[str, Any]] = []

    def _add(pii_type: str, start: int, end: int, priority: int = 5):
        if start < end and text[start:end].strip():
            # Never re-flag spans that are already redacted (`#` sentinel in masked_probe)
            probe_slice = masked_probe[start:end].strip(" ,.;:-")
            if not probe_slice or set(probe_slice) == {"#"} or probe_slice.startswith("#"):
                return
            raw_spans.append({
                "type": pii_type,
                "start": start,
                "end": end,
                "value": text[start:end],
                "priority": priority,
            })

    # 1. GSTIN (15 chars) — higher priority than embedded PAN
    for m in re.finditer(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b", norm_probe, re.IGNORECASE):
        _add("pii_tax_id", m.start(), m.end(), priority=10)

    # 2. PAN (10 chars)
    for m in re.finditer(r"\b[A-Z]{5}\d{4}[A-Z]\b", norm_probe):
        _add("pii_pan", m.start(), m.end(), priority=9)

    # 3. Aadhaar (full 12-digit space/hyphen grouped or masked XXXX XXXX 1234), guarded against E-way Bills, Ack No, A/c No
    def _is_valid_aadhaar_ctx(start: int, end: int, digits_str: str, is_masked: bool) -> bool:
        l_start = norm_probe.rfind("\n", 0, start) + 1
        l_end = norm_probe.find("\n", end)
        if l_end == -1:
            l_end = len(norm_probe)
        line_ctx = norm_probe[l_start:l_end].lower()
        prefix_ctx = norm_probe[max(l_start, start - 28):start].lower()
        has_aadhaar_kw = bool(re.search(r"aadhaar|uidai|आधार|آدھار|ஆதார்|ఆధార్", line_ctx))
        if is_masked:
            if re.search(r"(?:\ba\s*/\s*[ce]\b|account|acc|खाता|iban)", prefix_ctx) and not has_aadhaar_kw:
                return False
            return True
        is_non_aadhaar_ctx = bool(
            re.search(r"e-?way\s*bill|ack\s*no|irn|invoice|challan|l\.?r\.?\s*no|\ba\s*/\s*[ce]\b|account|खाता|iban|utr|ref\s*no", line_ctx)
        )
        if is_non_aadhaar_ctx and not has_aadhaar_kw:
            return False
        return has_aadhaar_kw or verhoeff_validate(digits_str)

    for m in re.finditer(r"(?<![\dA-Za-z])(?:[2-9]\d{3}[\s\-]\d{4}[\s\-]\d{4}|XXXX[\s\-]?XXXX[\s\-]?\d{4})(?![\dA-Za-z])", norm_probe, re.IGNORECASE):
        is_m = "x" in m.group(0).lower()
        if _is_valid_aadhaar_ctx(m.start(), m.end(), m.group(0), is_m):
            _add("pii_aadhaar", m.start(), m.end(), priority=9)
    for m in re.finditer(r"\b[2-9]\d{11}\b", norm_probe):
        if _is_valid_aadhaar_ctx(m.start(), m.end(), m.group(0), False):
            _add("pii_aadhaar", m.start(), m.end(), priority=7)

    # 4. US SSN / Spanish DNI-NIE / Indian Voter EPIC / Passport
    for m in re.finditer(r"\b\d{3}-\d{2}-\d{4}\b", norm_probe):
        _add("pii_ssn", m.start(), m.end(), priority=9)
    for m in re.finditer(r"\b[XYZ]\d{7}[A-Z]\b", norm_probe):
        _add("pii_gov_id", m.start(), m.end(), priority=8)
    for m in re.finditer(r"\b[A-Z]{3}\d{7}\b", norm_probe):
        _add("pii_gov_id", m.start(), m.end(), priority=7)

    # 5. UPI ID & Email
    upi_handles = {"okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "ibl", "upi", "axl", "apl"}
    for m in re.finditer(r"\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+)\b", norm_probe):
        domain = m.group(2).lower()
        if domain in upi_handles:
            _add("pii_upi", m.start(), m.end(), priority=10)
        elif "." in domain:
            _add("pii_email", m.start(), m.end(), priority=10)

    # 6. Payment Card Numbers (13-19 digits passing Luhn)
    for m in re.finditer(r"\b(?:\d{4}[\s\-]){3}\d{1,4}\b", norm_probe):
        if luhn_validate(m.group(0)):
            _add("pii_card_no", m.start(), m.end(), priority=10)

    # 7. Bank Account Numbers, Masked A/c, IBAN & IFSC (must contain >=3 digits to avoid matching plain words)
    for m in re.finditer(r"(?:\bA\s*/\s*[ce]\b(?:[ \t]*No\.?)?|Account(?:[ \t]*No\.?)?|ACC|खाता(?:[ \t]*क्र\.?)?|IBAN)[ \t:\-\.]+(?=[X\*0-9A-Z\-]*\d{3})([X\*0-9A-Z\-]{6,26})", norm_probe, re.IGNORECASE):
        _add("pii_account_no", m.start(1), m.end(1), priority=9)
    for m in re.finditer(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", norm_probe):
        _add("pii_ifsc", m.start(), m.end(), priority=8)

    # 8. Phone / Mobile Numbers (Indian +91 / 10-digit mobile / STD landline + US/EU formats)
    for m in re.finditer(r"(?<!\d)(?:\+91[\-\s]?)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)", norm_probe):
        _add("pii_phone", m.start(), m.end(), priority=8)
    for m in re.finditer(r"(?<!\d)0\d{2,4}[\-\s]\d{4}[\-\s]?\d{3,4}(?!\d)", norm_probe):
        _add("pii_phone", m.start(), m.end(), priority=8)
    for m in re.finditer(r"(?<!\d)\d{3}-\d{3}-\d{4}(?!\d)", norm_probe):
        _add("pii_phone", m.start(), m.end(), priority=8)

    # 9. Vehicle Registration Number (Indian RTO format)
    for m in re.finditer(r"\b[A-Z]{2}\s?\d{2}\s?[A-Z]{1,2}\s?\d{4}\b", norm_probe):
        _add("pii_vehicle_no", m.start(), m.end(), priority=8)

    # 10. Medical / Hospital Patient Identifiers (UHID / MRN / IPD)
    for m in re.finditer(r"(?:UHID|MRN|IPD(?:\s*No\.?)?)[\s:\-#]+([A-Z0-9\-/]{4,18})", norm_probe, re.IGNORECASE):
        _add("pii_medical_id", m.start(1), m.end(1), priority=9)

    # 11. Contextual Full Person Names (Honorifics & Explicit Labels across Indic + EN/ES/FR)
    # Note per Karmyug policy: standalone single first name without honorific/label is left untouched;
    # honorific + name or explicit field label + full name is redacted.
    _NON_NAME_GUARD = (
        r"(?:Court|Judge|Order|No|Rs|Ltd|Pvt|Hospital|Clinic|Bank|Plaintiff|Defendant|Versus|Aged|Age|"
        r"MBBS|MD|MS|DNB|FRCS|MRCP|PhD|BSc|MSc|General|Medicine|Reg)\b"
    )
    en_honorific_pat = (
        r"(?:\b(?:Mr|Mrs|Ms|Shri|Smt|Kumari|Dr)\.?\s+)(?!"
        + _NON_NAME_GUARD
        + r")([A-Z][A-Za-z0-9]+(?:\s+(?!"
        + _NON_NAME_GUARD
        + r")[A-Z][A-Za-z0-9]+|\s+[A-Z]\.?\b){0,3})"
    )
    for m in re.finditer(en_honorific_pat, masked_probe):
        _add("pii_person_name", m.start(1), m.end(1), priority=8)

    en_label_name_pat = r"(?:Patient\s*Name|Applicant\s*Name|Account\s*Holder|Father'?s?(?:\s*or\s*Spouse'?s?)?\s*Name|Nominee\s*Name|Full\s*Name|Nombre|Nom(?:\s*complet)?)[\s:]+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,3})"
    for m in re.finditer(en_label_name_pat, masked_probe):
        _add("pii_person_name", m.start(1), m.end(1), priority=8)

    # Indic honorifics (श्री / श्रीमती / திரு. / திருமதி. / శ్రీ / جناب)
    indic_hon_pat = r"(?:श्री\.?|श्रीमती\.?|कुमारी|திரு\.?\s*(?:ரா\.\s*)?|திருமதி\.?|శ్రీ\s*|جناب\s+)([\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F\u0600-\u06FF\.]+(?:\s+[\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F\u0600-\u06FF\.]+){0,3})"
    for m in re.finditer(indic_hon_pat, masked_probe):
        _add("pii_person_name", m.start(1), m.end(1), priority=8)

    # 12. Residential / Street Addresses & PIN Codes (same-line match, no newline bleed)
    addr_label_pat = r"(?:(?:Address|पता|पत्ता|முகவரி|చిరునామా|پتہ|Dirección|Adresse)[ \t]*:[ \t]*|\br/o[ \t]+)([^\r\n]{8,75})"
    for m in re.finditer(addr_label_pat, masked_probe, re.IGNORECASE):
        val = m.group(1).rstrip(" .,;")
        val = re.split(r"\.{3,}|\b(?:Plaintiff|Defendant|Versus)\b", val)[0].rstrip(" .,;")
        if len(val) >= 6 and not val.lower().startswith("account"):
            _add("pii_address", m.start(1), m.start(1) + len(val), priority=7)

    street_pat = r"\b((?:Shop|Flat|Plot|House|Door)\s*(?:No\.?\s*)?[A-Z0-9\-]+[,\.]\s*[A-Za-z0-9,\.\-\s]{8,60}\b\d{6}\b)"
    for m in re.finditer(street_pat, norm_probe, re.IGNORECASE):
        _add("pii_address", m.start(1), m.end(1), priority=8)

    return _resolve_non_overlapping_spans(raw_spans)


def _resolve_non_overlapping_spans(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Selects non-overlapping spans prioritizing higher specificity & longer coverage."""
    if not spans:
        return []
    ranked = sorted(spans, key=lambda s: (-s["priority"], -(s["end"] - s["start"]), s["start"]))
    kept: List[Dict[str, Any]] = []
    for cand in ranked:
        overlaps = any(not (cand["end"] <= k["start"] or cand["start"] >= k["end"]) for k in kept)
        if not overlaps:
            kept.append({
                "type": cand["type"],
                "start": cand["start"],
                "end": cand["end"],
                "value": cand["value"],
            })
    kept.sort(key=lambda s: s["start"])
    return kept


def redact_text(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Replaces detected PII spans in `text` with `[PII_<TYPE>]` tags without corrupting string offsets."""
    spans = detect_pii(text)
    redacted = text
    for span in sorted(spans, key=lambda s: s["start"], reverse=True):
        tag = f"[{span['type'].upper()}]"
        redacted = redacted[:span["start"]] + tag + redacted[span["end"]:]
    return redacted, spans


def _safe_preview(val: str) -> str:
    if not val:
        return ""
    v = val.strip()
    if len(v) <= 4:
        return "***"
    return f"{v[:2]}***{v[-2:]}"


def redact_document(
    doc: PageDocument,
    orig_img: np.ndarray,
    redact_photos: bool = False,
    redact_signatures: bool = False,
) -> Tuple[PageDocument, np.ndarray, List[PIISpanRecord]]:
    """
    Produces a synchronized Advanced PII-redacted copy of `(PageDocument, redacted_img, pii_audit_records)`:
      1. KVE `fields` redaction: masks sensitive keys in `fields`, corresponding `lines`/`words`, and `value_poly` pixels.
      2. Full-text `lines` & `words` sweep: catches unstructured/inline PII across Indic & Global scripts and masks word polygons.
      3. QR code PII check: masks decoded payload + QR image region if QR encodes PII/IDs.
      4. Configurable visual mark masking: masks `photo` (`--redact-photos`) and `signature` (`--redact-signatures`) polygons.
    """
    red_doc = copy.deepcopy(doc)
    red_img = orig_img.copy()
    audit_log: List[PIISpanRecord] = []
    polys_to_mask: List[List[List[int]]] = []

    line_map = {l.id: l for l in red_doc.lines}

    # --- Layer 1: KVE Field-Driven Redaction ---
    for fld in red_doc.fields:
        key_clean = fld.key.split("[")[0].split(".")[-1].lower()
        pii_tag_name = SENSITIVE_FIELD_KEY_MAP.get(fld.key.lower()) or SENSITIVE_FIELD_KEY_MAP.get(key_clean)
        if not pii_tag_name or fld.state != "filled" or not fld.value:
            continue

        tag_token = f"[{pii_tag_name}]"
        orig_val = str(fld.value)
        audit_log.append(PIISpanRecord(
            page_id=red_doc.page_id,
            pii_type=pii_tag_name.lower(),
            source_layer="kv_field",
            element_id=fld.key,
            original_preview=_safe_preview(orig_val),
            replacement_tag=tag_token,
            poly=fld.value_poly,
        ))
        polys_to_mask.append(fld.value_poly)

        # Mask exact value substring inside linked `value_lines` & their `words`
        val_tokens = [t for t in orig_val.split() if len(t) >= 2]
        for lid in fld.value_lines:
            if lid not in line_map:
                continue
            ln = line_map[lid]
            if orig_val in ln.text:
                ln.text = ln.text.replace(orig_val, tag_token)
            else:
                # Token-level fallback when value spans multiple boxed digits/words (e.g. MEERA SURESH KULKARNI)
                for vt in val_tokens:
                    if vt in ln.text and not vt.startswith("[PII_"):
                        ln.text = ln.text.replace(vt, tag_token)
            for w in ln.words:
                if w.text == orig_val or (len(w.text) >= 2 and w.text in val_tokens):
                    polys_to_mask.append(w.poly)
                    w.text = tag_token

        fld.value = tag_token
        fld.normalised = tag_token

    # --- Layer 2: Full-Page Line & Word Sweep (Unstructured / Inline PII) ---
    for ln in red_doc.lines:
        red_line_txt, spans = redact_text(ln.text)
        if spans:
            for sp in spans:
                tag_token = f"[{sp['type'].upper()}]"
                audit_log.append(PIISpanRecord(
                    page_id=red_doc.page_id,
                    pii_type=sp["type"],
                    source_layer="line_word",
                    element_id=ln.id,
                    original_preview=_safe_preview(sp["value"]),
                    replacement_tag=tag_token,
                    poly=ln.poly,
                ))
                # Mask matching word polygons inside this line
                sp_tokens = [t.strip(",.:;()") for t in sp["value"].split() if t.strip(",.:;()")]
                matched_any_word = False
                for w in ln.words:
                    wt_clean = w.text.strip(",.:;()")
                    if wt_clean and not wt_clean.startswith("[PII_") and any(
                        wt_clean == st or (len(wt_clean) >= 3 and wt_clean in st) or (len(st) >= 3 and st in wt_clean)
                        for st in sp_tokens
                    ):
                        polys_to_mask.append(w.poly)
                        w.text = tag_token
                        matched_any_word = True
                if not matched_any_word:
                    polys_to_mask.append(ln.poly)
            ln.text = red_line_txt

        # Also check individual words directly in case a single word holds an email/PAN/phone
        for w in ln.words:
            if w.text.startswith("[PII_"):
                continue
            rw_txt, w_spans = redact_text(w.text)
            if w_spans:
                polys_to_mask.append(w.poly)
                w.text = rw_txt

    # --- Layer 3: QR Payloads & Configurable Biometric Marks (`photo` / `signature`) ---
    for idx, mk in enumerate(red_doc.marks):
        if mk.type == "qr" and mk.decoded:
            red_qr, qr_spans = redact_text(mk.decoded)
            # Also check key=value segments inside QR payloads (Seller:, Buyer:, cert=)
            has_id_kv = bool(re.search(r"(?:Seller|Buyer|cert|PAN|Aadhaar|Name)[:=]\s*[A-Za-z0-9\-]+", mk.decoded, re.IGNORECASE))
            if qr_spans or has_id_kv:
                red_qr = re.sub(
                    r"((?:Seller|Buyer|cert|PAN|Aadhaar|Name)[:=])\s*([A-Za-z0-9\-]+)",
                    r"\1[PII_QR_ID]",
                    red_qr,
                    flags=re.IGNORECASE,
                )
                audit_log.append(PIISpanRecord(
                    page_id=red_doc.page_id,
                    pii_type="pii_qr_payload",
                    source_layer="qr_decoded",
                    element_id=f"mark_qr_{idx+1}",
                    original_preview=_safe_preview(mk.decoded),
                    replacement_tag="[PII_QR_REDACTED]",
                    poly=mk.poly,
                ))
                mk.decoded = red_qr
                polys_to_mask.append(mk.poly)

        elif mk.type == "photo" and redact_photos:
            audit_log.append(PIISpanRecord(
                page_id=red_doc.page_id,
                pii_type="pii_biometric_photo",
                source_layer="visual_mark",
                element_id=f"mark_photo_{idx+1}",
                original_preview="[PHOTO]",
                replacement_tag="[PII_PHOTO_REDACTED]",
                poly=mk.poly,
            ))
            polys_to_mask.append(mk.poly)

        elif mk.type == "signature" and redact_signatures:
            audit_log.append(PIISpanRecord(
                page_id=red_doc.page_id,
                pii_type="pii_handwritten_signature",
                source_layer="visual_mark",
                element_id=f"mark_signature_{idx+1}",
                original_preview="[SIGNATURE]",
                replacement_tag="[PII_SIGNATURE_REDACTED]",
                poly=mk.poly,
            ))
            polys_to_mask.append(mk.poly)

    # Apply ink-snapped solid polygon blackout masks onto `red_img` so character edges never peek out
    # and adjacent lines above/below are never clipped by loose whitespace.
    h_img, w_img = red_img.shape[:2]
    gray_red = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY) if len(orig_img.shape) == 3 else orig_img

    def _snap_text_poly_to_ink(poly: List[List[int]], pad_x: int = 2, pad_y: int = 2) -> List[List[int]]:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x1, x2 = max(0, min(xs)), min(w_img, max(xs))
        y1, y2 = max(0, min(ys)), min(h_img, max(ys))
        if x2 <= x1 or y2 <= y1:
            return poly
        # Only snap single-line text boxes (height <= 55px); larger boxes (multi-line/QR/photo) keep exact bounds
        if (y2 - y1) > 55:
            return [
                [max(0, x1 - pad_x), max(0, y1 - pad_y)],
                [min(w_img, x2 + pad_x), max(0, y1 - pad_y)],
                [min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)],
                [max(0, x1 - pad_x), min(h_img, y2 + pad_y)],
            ]
        sy1 = max(0, y1 - 4)
        sy2 = min(h_img, y2 + 12)
        roi = gray_red[sy1:sy2, x1:x2]
        if roi.size == 0:
            return poly
        row_ink = np.sum(roi < 175, axis=1) > 0
        bands: List[Tuple[int, int]] = []
        in_b = False
        b_start = 0
        gap_cnt = 0
        for ri, has_i in enumerate(row_ink):
            if has_i:
                if not in_b:
                    b_start = ri
                    in_b = True
                gap_cnt = 0
            elif in_b:
                gap_cnt += 1
                if gap_cnt > 3:
                    bands.append((sy1 + b_start, sy1 + ri - gap_cnt + 1))
                    in_b = False
        if in_b:
            bands.append((sy1 + b_start, sy1 + len(row_ink)))
        if bands:
            # Choose the ink band with maximum overlap with [y1, y2]
            best_b = max(bands, key=lambda b: (max(0, min(b[1], y2) - max(b[0], y1)), b[1] - b[0]))
            if max(0, min(best_b[1], y2) - max(best_b[0], y1)) > 0:
                y1, y2 = best_b[0], best_b[1]
                band_roi = gray_red[y1:y2, x1:x2]
                col_xs = np.where(np.sum(band_roi < 175, axis=0) > 0)[0]
                if col_xs.size > 0:
                    x1, x2 = x1 + int(col_xs[0]), x1 + int(col_xs[-1]) + 1
        return [
            [max(0, x1 - pad_x), max(0, y1 - pad_y)],
            [min(w_img, x2 + pad_x), max(0, y1 - pad_y)],
            [min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)],
            [max(0, x1 - pad_x), min(h_img, y2 + pad_y)],
        ]

    for poly in polys_to_mask:
        if poly and len(poly) == 4:
            snapped = _snap_text_poly_to_ink(poly, pad_x=2, pad_y=2)
            pts_arr = np.array(snapped, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(red_img, [pts_arr], color=(15, 15, 15))

    red_doc.meta.pii = "redacted"

    # --- Layer 4: Cross-Line Paragraph Boundary Sweep & Wrapped Honorific Name Coverage ---
    # 1. Catch wrapped person names after honorifics (e.g. `திரு. [PII_PERSON_NAME]` on line i -> `செந்தில்குமார்,` on line i+1)
    hon_end_re = re.compile(
        r"(?:श्री\.?|श्रीमती\.?|कुमारी|திரு\.?|திருமதி\.?|శ్రీ|Mr\.?|Mrs\.?|Ms\.?|Shri|Smt\.?|Dr\.?)(?:\s+\[PII_PERSON_NAME\])?$"
    )
    for i in range(len(red_doc.lines) - 1):
        ln_cur = red_doc.lines[i]
        ln_nxt = red_doc.lines[i + 1]
        if hon_end_re.search(ln_cur.text.strip()):
            m_lead = re.match(
                r"^([\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F\u0600-\u06FF\u200c\u200dA-Za-z\.]+(?:\s+[\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F\u0600-\u06FF\u200c\u200dA-Za-z\.]+){0,2})(?=\s*(?:,|த/பெ\.?|s/o|w/o|d/o|\())",
                ln_nxt.text.strip(),
                re.IGNORECASE,
            )
            if m_lead:
                lead_name = m_lead.group(1).strip()
                if lead_name and not lead_name.startswith("[PII_"):
                    lead_toks = [t.strip(",.:;()") for t in lead_name.split() if t.strip(",.:;()")]
                    ln_nxt.text = "[PII_PERSON_NAME]" + ln_nxt.text[len(m_lead.group(1)):]
                    for w in ln_nxt.words:
                        wt_c = w.text.strip(",.:;()")
                        if wt_c and wt_c in lead_toks:
                            snapped_w = _snap_text_poly_to_ink(w.poly, pad_x=4, pad_y=2)
                            cv2.fillPoly(red_img, [np.array(snapped_w, dtype=np.int32).reshape((-1, 1, 2))], color=(15, 15, 15))
                            w.text = w.text.replace(wt_c, "[PII_PERSON_NAME]")
                    audit_log.append(PIISpanRecord(
                        page_id=red_doc.page_id,
                        pii_type="pii_person_name",
                        source_layer="line_word",
                        element_id=ln_nxt.id,
                        original_preview=_safe_preview(lead_name),
                        replacement_tag="[PII_PERSON_NAME]",
                        poly=ln_nxt.words[0].poly if ln_nxt.words else ln_nxt.poly,
                    ))

    # 2. Catch cases where a prefix like 'r/o' or 'Address:' sits at the end of line i and value starts on line i+1
    for i in range(len(red_doc.lines) - 1):
        combined = red_doc.lines[i].text + " " + red_doc.lines[i + 1].text
        _, cross_spans = redact_text(combined)
        split_pos = len(red_doc.lines[i].text)
        for sp in cross_spans:
            if sp["start"] <= split_pos < sp["end"]:
                tag_tok = f"[{sp['type'].upper()}]"
                tail_len = sp["end"] - (split_pos + 1)
                if tail_len > 0:
                    red_doc.lines[i + 1].text = tag_tok + red_doc.lines[i + 1].text[tail_len:]
                    pts2 = np.array(red_doc.lines[i + 1].poly, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(red_img, [pts2], color=(15, 15, 15))

    for ln in red_doc.lines:
        ln.text, _ = redact_text(ln.text)
    for fld in red_doc.fields:
        if isinstance(fld.value, str):
            fld.value, _ = redact_text(fld.value)
        if isinstance(fld.normalised, str):
            fld.normalised, _ = redact_text(fld.normalised)

    return red_doc, red_img, audit_log


def verify_zero_pii_leaks(doc: PageDocument, compiled_md: str = "") -> List[Dict[str, Any]]:
    """
    Zero-tolerance post-redaction audit gate: scans every line, field, QR payload, and Markdown string
    for any unredacted PII leak. Returns an empty list only when 100% clean.
    """
    leaks: List[Dict[str, Any]] = []
    for ln in doc.lines:
        for sp in detect_pii(ln.text):
            leaks.append({"location": f"line:{ln.id}", **sp})
    for fld in doc.fields:
        if isinstance(fld.value, str):
            for sp in detect_pii(fld.value):
                leaks.append({"location": f"field:{fld.key}", **sp})
    for idx, mk in enumerate(doc.marks):
        if mk.decoded:
            for sp in detect_pii(mk.decoded):
                leaks.append({"location": f"mark_qr:{idx+1}", **sp})
    if compiled_md:
        for sp in detect_pii(compiled_md):
            leaks.append({"location": "markdown", **sp})
    return leaks
