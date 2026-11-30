import os
import re
from typing import Optional, Tuple, Dict, Any, List
from .taxonomy import DOC_TYPE_REGISTRY, detect_scripts_and_languages
from .schema import DocumentMeta, FileMappingRecord


class DocumentGeneralizer:
    """
    Content-driven document classifier & customer-label verifier.
    Handles unreliable customer-submitted filenames/categories (e.g. `receipts.jpg`, `bank statements.jpeg`),
    verifies them against actual extracted text, structural cues (tables, formulas, QR codes), and scripts,
    and outputs canonical `doc-qa-kve/0.1` DocumentMeta + FileMappingRecord.
    """

    def parse_customer_hint(self, image_path: str, explicit_hint: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
        """
        Extracts any noisy user-submitted label from `explicit_hint`, parent folder name, or filename
        (e.g., `bank statements (2).jpeg` -> raw_hint='bank statements', mapped_doc_type='bank_statement').
        """
        candidates = []
        if explicit_hint and explicit_hint.strip():
            candidates.append(explicit_hint.strip())

        basename = os.path.splitext(os.path.basename(image_path))[0]
        parent = os.path.basename(os.path.dirname(os.path.abspath(image_path)))

        # Ignore generic camera/timestamp names like IMG_2026..., photo_2026..., scan_001
        clean_base = re.sub(r"[\d_\-\(\)\[\]\.]+", " ", basename).strip().lower()
        if clean_base and clean_base not in {"img", "photo", "image", "scan", "whatsapp image", "doc", "page", "e"}:
            candidates.append(clean_base)

        clean_parent = re.sub(r"[\d_\-]+", " ", parent).strip().lower()
        if clean_parent and clean_parent not in {"images", "input", "uploads", "data", "synthetic data", "raw"}:
            candidates.append(clean_parent)

        raw_hint = candidates[0] if candidates else None
        if not raw_hint:
            return None, None

        norm_hint = raw_hint.lower().strip()
        for dtype, spec in DOC_TYPE_REGISTRY.items():
            if dtype.replace("_", " ") in norm_hint or norm_hint in dtype.replace("_", " "):
                return raw_hint, dtype
            for alias in spec.get("aliases", []):
                alias_clean = alias.lower().replace("_", " ")
                if alias_clean in norm_hint or norm_hint in alias_clean:
                    return raw_hint, dtype

        return raw_hint, None

    @staticmethod
    def _keyword_matches(kw: str, text_lower: str) -> bool:
        kw_low = kw.lower().strip()
        if not kw_low:
            return False
        if all(ord(c) < 128 for c in kw_low):
            left_b = r"\b" if kw_low[0].isalnum() else ""
            right_b = r"\b" if kw_low[-1].isalnum() else ""
            return bool(re.search(left_b + re.escape(kw_low) + right_b, text_lower))
        return kw_low in text_lower

    def generalize(
        self,
        image_path: str,
        full_text: str,
        has_tables: bool = False,
        has_formulas: bool = False,
        qr_payloads: Optional[List[str]] = None,
        capture_info: Optional[Dict[str, Any]] = None,
        explicit_hint: Optional[str] = None,
        seq_index: int = 1,
        vlm_suggested_doc_type: Optional[str] = None,
    ) -> Tuple[str, DocumentMeta, FileMappingRecord]:
        """
        Determines canonical `(page_id, DocumentMeta, FileMappingRecord)` from content, overriding unreliable hints.
        """
        raw_hint, hinted_dtype = self.parse_customer_hint(image_path, explicit_hint=explicit_hint)
        scripts, languages = detect_scripts_and_languages(full_text)
        text_lower = (full_text or "").lower()
        qr_joined = " ".join(qr_payloads or []).lower()

        scores: Dict[str, float] = {dtype: 0.0 for dtype in DOC_TYPE_REGISTRY}

        # 1. Score keyword matches from actual document text
        for dtype, spec in DOC_TYPE_REGISTRY.items():
            for kw in spec.get("keywords", []):
                if self._keyword_matches(kw, text_lower):
                    scores[dtype] += 2.5

        # 2. Structural & QR heuristics
        if "irn:" in qr_joined or "seller:" in qr_joined or "gstin" in text_lower:
            scores["gst_tax_invoice"] += 6.0
        if "cert=" in qr_joined or "certificate no" in text_lower:
            scores["income_certificate"] += 4.5
        if has_formulas or ("solve" in text_lower and "=" in text_lower):
            scores["answer_booklet_page"] += 6.0
        if has_tables and ("opening balance" in text_lower or "closing balance" in text_lower):
            scores["bank_statement"] += 5.0
        if not has_tables and len(text_lower) > 250 and scripts[0] in {"Beng", "Deva", "Latn", "Taml", "Telu"}:
            # Long narrative prose without KV colons often indicates a book page
            colon_count = full_text.count(":")
            if colon_count <= 1:
                scores["book_page"] += 3.5

        # 3. Incorporate VLM semantic classification if provided and registered
        if vlm_suggested_doc_type and vlm_suggested_doc_type in scores:
            scores[vlm_suggested_doc_type] += 7.0

        # 4. Weak prior (+0.8) for customer hint ONLY as tie-breaker when content is ambiguous
        if hinted_dtype and hinted_dtype in scores:
            scores[hinted_dtype] += 0.8

        best_dtype, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score < 1.5:
            best_dtype = hinted_dtype if hinted_dtype else "general_document"
            confidence = 0.55 if hinted_dtype else 0.45
        else:
            confidence = min(0.99, 0.65 + 0.04 * best_score)

        spec = DOC_TYPE_REGISTRY[best_dtype]
        family = spec["family"]
        unit = spec["unit"]

        # Detect whether customer hint was unreliable / overridden
        was_reclassified = False
        if raw_hint is None:
            reason = f"Auto-generalized from document content ({best_dtype})"
            was_reclassified = True
        elif hinted_dtype != best_dtype:
            reason = f"Overrode unreliable customer hint '{raw_hint}' -> '{best_dtype}' based on content"
            was_reclassified = True
        else:
            reason = f"Verified customer hint '{raw_hint}' matches '{best_dtype}'"

        # Detect Indian state code if present (GSTIN prefix, vehicle code, address, or language)
        state_code = self._infer_state_code(full_text, languages)

        cap = capture_info or {}
        capture_mode = cap.get("capture", "scan")
        quality_flags = cap.get("quality_flags", [])
        print_tech = cap.get("print_tech", ["laser"])
        density = cap.get("density", "standard")
        orientation = cap.get("orientation", 0)

        page_id = f"DOC_{seq_index:04d}_{best_dtype}"

        meta = DocumentMeta(
            family=family,
            doc_type=best_dtype,
            languages=languages,
            scripts=scripts,
            state=state_code,
            era="2016-2026",
            print_tech=print_tech,
            capture=capture_mode,
            orientation=orientation,
            quality_flags=quality_flags,
            density=density,
            unit=unit,
            source="customer_upload",
            pii="unredacted",
            consent_id=None,
        )

        mapping = FileMappingRecord(
            original_file=os.path.basename(image_path),
            submitted_hint=raw_hint,
            page_id=page_id,
            verified_family=family,
            verified_doc_type=best_dtype,
            languages=languages,
            scripts=scripts,
            unit=unit,
            was_reclassified=was_reclassified,
            confidence=confidence,
            classification_reason=reason,
        )

        return page_id, meta, mapping

    def _infer_state_code(self, text: str, languages: List[str]) -> str:
        t = text or ""
        # Check GSTIN state code prefix
        gst_m = re.search(r"\b(\d{2})[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b", t)
        gst_state_map = {
            "27": "MH", "29": "KA", "33": "TN", "36": "TG", "37": "AP",
            "19": "WB", "23": "MP", "22": "CG", "07": "DL", "09": "UP", "24": "GJ",
        }
        if gst_m and gst_m.group(1) in gst_state_map:
            return gst_state_map[gst_m.group(1)]

        tl = t.lower()
        city_map = [
            (["pune", "mumbai", "nashik", "maharashtra", "महाराष्ट्र", "वडगाव"], "MH"),
            (["bengaluru", "bangalore", "karnataka"], "KA"),
            (["coimbatore", "chennai", "tamil nadu", "tn-", "கோயம்புத்தூர்"], "TN"),
            (["indore", "bhopal", "m.p.", "madhya pradesh"], "MP"),
            (["bhilai", "raipur", "chhattisgarh", "छत्तीसगढ़"], "CG"),
            (["hyderabad", "telangana"], "TG"),
            (["kolkata", "west bengal"], "WB"),
        ]
        for kws, code in city_map:
            if any(k in tl or k in t for k in kws):
                return code

        lang_fallback = {"mr": "MH", "ta": "TN", "bn": "WB", "te": "TG", "ur": "TG"}
        for lg in languages:
            if lg in lang_fallback:
                return lang_fallback[lg]
        return "NA"
