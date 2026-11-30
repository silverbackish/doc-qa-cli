import json
import os
import cv2
import numpy as np
import pytest

from doc_qa.schema import (
    PageDocument,
    ImageInfo,
    DocumentMeta,
    LineItem,
    WordItem,
    RegionItem,
    TableItem,
    TableCell,
    FieldItem,
    MarkItem,
)
from doc_qa.compiler import (
    compile_markdown,
    validate_document,
    save_page_bundle,
    write_manifest_csv,
    write_file_mapping_csv,
)
from doc_qa.classifier import DocumentGeneralizer
from doc_qa.validators import (
    validate_field,
    normalize_indic_numerals,
    verhoeff_validate,
    luhn_validate,
)
from doc_qa.pii import (
    detect_pii,
    redact_text,
    redact_document,
    verify_zero_pii_leaks,
)
from doc_qa.qa_audit import (
    compute_polygon_iou,
    hungarian_match_polygons,
    compute_cer,
    compute_wer,
    QAAuditor,
)
from doc_qa.preprocess import unscale_bbox
from scripts.train_pipeline import export_training_datasets


def _build_sample_doc(page_id: str = "DOC_0001_gst_tax_invoice") -> PageDocument:
    return PageDocument(
        schema="doc-qa-kve/0.1",
        page_id=page_id,
        doc_id=page_id,
        page_no=1,
        image=ImageInfo(file=f"{page_id}.jpg", width=1000, height=1200),
        meta=DocumentMeta(
            family="F07 Invoices, bills and receipts",
            doc_type="gst_tax_invoice",
            languages=["en"],
            scripts=["Latn"],
            state="MH",
            unit="U3",
        ),
        lines=[
            LineItem(
                id="l1",
                poly=[[300, 40], [700, 40], [700, 80], [300, 80]],
                text="TAX INVOICE",
                script="Latn",
                mode="printed",
                words=[
                    WordItem(id="w1", poly=[[300, 40], [450, 40], [450, 80], [300, 80]], text="TAX"),
                    WordItem(id="w2", poly=[[460, 40], [700, 40], [700, 80], [460, 80]], text="INVOICE"),
                ],
            ),
            LineItem(
                id="l2",
                poly=[[80, 120], [520, 120], [520, 155], [80, 155]],
                text="Applicant Name: Rahul Ramesh Sharma",
                script="Latn",
                mode="printed",
                words=[
                    WordItem(id="w3", poly=[[80, 120], [240, 120], [240, 155], [80, 155]], text="Applicant Name:"),
                    WordItem(id="w4", poly=[[250, 120], [520, 120], [520, 155], [250, 155]], text="Rahul Ramesh Sharma"),
                ],
            ),
            LineItem(
                id="l3",
                poly=[[80, 170], [560, 170], [560, 205], [80, 205]],
                text="GSTIN: 27ABOFS4821K1ZO Mobile: 9822041376",
                script="Latn",
                mode="printed",
                words=[
                    WordItem(id="w5", poly=[[80, 170], [320, 170], [320, 205], [80, 205]], text="27ABOFS4821K1ZO"),
                    WordItem(id="w6", poly=[[330, 170], [560, 170], [560, 205], [330, 205]], text="9822041376"),
                ],
            ),
            LineItem(
                id="l4",
                poly=[[80, 260], [260, 260], [260, 295], [80, 295]],
                text="Item",
                script="Latn",
                mode="printed",
                words=[WordItem(id="w7", poly=[[80, 260], [260, 260], [260, 295], [80, 295]], text="Item")],
            ),
            LineItem(
                id="l5",
                poly=[[280, 260], [480, 260], [480, 295], [280, 295]],
                text="Amount",
                script="Latn",
                mode="printed",
                words=[WordItem(id="w8", poly=[[280, 260], [480, 260], [480, 295], [280, 295]], text="Amount")],
            ),
            LineItem(
                id="l6",
                poly=[[80, 310], [480, 310], [480, 345], [80, 345]],
                text="So <del>x = -3</del> x = 3",
                script="Latn",
                mode="handwritten",
                words=[WordItem(id="w9", poly=[[80, 310], [480, 310], [480, 345], [80, 345]], text="x=3")],
            ),
        ],
        regions=[
            RegionItem(id="r1", type="title", poly=[[300, 40], [700, 40], [700, 80], [300, 80]], lines=["l1"], order=1),
            RegionItem(id="r2", type="header", poly=[[80, 120], [560, 120], [560, 205], [80, 205]], lines=["l2", "l3"], order=2),
            RegionItem(id="r3", type="table", poly=[[80, 255], [490, 255], [490, 300], [80, 300]], lines=["l4", "l5"], order=3),
            RegionItem(id="r4", type="formula", poly=[[80, 360], [400, 360], [400, 400], [80, 400]], lines=[], order=4, latex="x^2 - 5x + 6 = 0"),
            RegionItem(id="r5", type="paragraph", poly=[[80, 310], [480, 310], [480, 345], [80, 345]], lines=["l6"], order=5),
            RegionItem(id="r6", type="photo", poly=[[780, 100], [920, 100], [920, 260], [780, 260]], lines=[], order=None),
            RegionItem(id="r7", type="signature", poly=[[700, 900], [920, 900], [920, 960], [700, 960]], lines=[], order=None),
        ],
        tables=[
            TableItem(
                id="t1",
                region="r3",
                n_rows=1,
                n_cols=2,
                cells=[
                    TableCell(row=0, col=0, header=True, poly=[[80, 255], [270, 255], [270, 300], [80, 300]], lines=["l4"]),
                    TableCell(row=0, col=1, header=True, poly=[[270, 255], [490, 255], [490, 300], [270, 300]], lines=["l5"]),
                ],
            )
        ],
        fields=[
            FieldItem(
                key="applicant_name",
                key_lines=["l2"],
                value_lines=["l2"],
                value="Rahul Ramesh Sharma",
                normalised="Rahul Ramesh Sharma",
                state="filled",
                value_poly=[[250, 120], [520, 120], [520, 155], [250, 155]],
            ),
            FieldItem(
                key="supplier_gstin",
                key_lines=["l3"],
                value_lines=["l3"],
                value="27ABOFS4821K1ZO",
                normalised="27ABOFS4821K1ZO",
                state="filled",
                value_poly=[[80, 170], [320, 170], [320, 205], [80, 205]],
            ),
        ],
        marks=[
            MarkItem(type="photo", poly=[[780, 100], [920, 100], [920, 260], [780, 260]], over_text=False),
            MarkItem(type="signature", poly=[[700, 900], [920, 900], [920, 960], [700, 960]], over_text=False),
            MarkItem(type="qr", poly=[[780, 300], [920, 300], [920, 440], [780, 440]], over_text=False, decoded="Seller:27ABOFS4821K1ZO"),
        ],
    )


def test_unscale_bbox():
    metadata = {"scale": 2.0, "crop_offset_x": 10, "crop_offset_y": 20}
    unscaled = unscale_bbox([100.0, 200.0, 50.0, 80.0], metadata)
    assert unscaled == [60.0, 120.0, 25.0, 40.0]


def test_multilingual_numerals_and_checksums():
    # Devanagari, Bengali, Tamil, Telugu, Standard Arabic-Indic, and Urdu digits
    assert normalize_indic_numerals("१२३४५६७८९०")[0] == "1234567890"
    assert normalize_indic_numerals("০১২৩৪৫")[0] == "012345"
    assert normalize_indic_numerals("௦௧௨௩௪")[0] == "01234"
    assert normalize_indic_numerals("౦౧౨౩౪")[0] == "01234"
    assert normalize_indic_numerals("٠١٢٣٤٥٦٧٨٩")[0] == "0123456789"
    assert normalize_indic_numerals("۰۱۲۳۴۵۶۷۸۹")[0] == "0123456789"

    # Indian Lakh formatting & ISO Date
    ok, amt, _ = validate_field("grand_total", "₹ 1,37,340.00/-")
    assert ok is True and amt == 137340.0

    ok, dt, _ = validate_field("invoice_date", "२९/१०/२०२६")
    assert ok is True and dt == "2026-10-29"

    # Luhn valid test card
    assert luhn_validate("4532 0151 1283 0366") is True
    assert luhn_validate("4532 0151 1283 0367") is False


def test_schema_validation_and_markdown_compiler():
    doc = _build_sample_doc()
    errs = validate_document(doc)
    assert errs == []

    md = compile_markdown(doc)
    assert "# TAX INVOICE" in md
    assert "<table>\n<tr><th>Item</th><th>Amount</th></tr>\n</table>" in md
    assert "$$ x^2 - 5x + 6 = 0 $$" in md
    assert "<del>x = -3</del>" in md


def test_content_generalizer_overrides_unreliable_customer_labels():
    gen = DocumentGeneralizer()

    # Customer wrongly named an Urdu public notice "bank statements.jpeg"
    urdu_text = "دفترِ بلدیہ اطلاعِ عام نمبر: ب/آب/۲۰۲۶/۴۱۷ تاریخ: ۲ نومبر ۲۰۲۶ کمشنر"
    _, meta_ur, map_ur = gen.generalize("bank statements.jpeg", urdu_text, seq_index=1)
    assert meta_ur.doc_type == "public_notice"
    assert "ur" in meta_ur.languages
    assert map_ur.was_reclassified is True

    # Customer wrongly named a Spanish invoice "prescription.jpg"
    es_text = "FACTURA N° 2026-091 Cliente: Juan Perez Dirección: Calle Mayor 12 Importe IVA Subtotal Total a pagar: 450.00"
    _, meta_es, map_es = gen.generalize("prescription.jpg", es_text, has_tables=True, seq_index=2)
    assert meta_es.doc_type == "gst_tax_invoice"
    assert "es" in meta_es.languages
    assert map_es.was_reclassified is True

    # Customer wrongly named a French hospital bill "cheque.png"
    fr_text = "Facture d'hôpital Montant TTC Société Médecin Admission Inpatient Final Bill Hospital"
    _, meta_fr, map_fr = gen.generalize("cheque.png", fr_text, has_tables=True, seq_index=3)
    assert meta_fr.doc_type == "hospital_final_bill"
    assert "fr" in meta_fr.languages
    assert map_fr.was_reclassified is True


def test_advanced_pii_redaction_and_configurable_biometrics():
    doc = _build_sample_doc()
    white_img = np.ones((1200, 1000, 3), dtype=np.uint8) * 255

    # 1. Default flags: photo & signature pixels remain untouched (255), text & QR PII masked!
    red_doc_1, red_img_1, logs_1 = redact_document(doc, white_img, redact_photos=False, redact_signatures=False)
    md_1 = compile_markdown(red_doc_1)
    assert verify_zero_pii_leaks(red_doc_1, md_1) == []
    assert red_doc_1.meta.pii == "redacted"
    assert int(red_img_1[150, 820, 0]) == 255   # Photo NOT blacked out when flag=False
    assert int(red_img_1[920, 750, 0]) == 255   # Signature NOT blacked out when flag=False
    assert int(red_img_1[135, 300, 0]) < 30     # Applicant Name value_poly IS blacked out!
    assert int(red_img_1[350, 820, 0]) < 30     # QR containing Seller GSTIN IS blacked out!

    # 2. Configurable flags enabled: both photo & signature polygons masked!
    red_doc_2, red_img_2, logs_2 = redact_document(doc, white_img, redact_photos=True, redact_signatures=True)
    assert int(red_img_2[150, 820, 0]) < 30     # Photo blacked out
    assert int(red_img_2[920, 750, 0]) < 30     # Signature blacked out
    assert len(logs_2) >= len(logs_1) + 2

    # 3. E-way bill / masked Bank A/c (including OCR typo A/e) NOT falsely flagged as Aadhaar, and full 3-word names masked
    sp_eway = detect_pii("E-way Bill No.: 3415 2286 0917 | A/e XXXXXXXX7710 | Shri Prakash Bhimrao Jadhav")
    types_by_val = {s["value"]: s["type"] for s in sp_eway}
    assert "3415 2286 0917" not in types_by_val
    assert types_by_val.get("XXXXXXXX7710") == "pii_account_no"
    assert types_by_val.get("Prakash Bhimrao Jadhav") == "pii_person_name"


def test_polygon_hungarian_qa_auditor_and_training_export(tmp_path):
    doc = _build_sample_doc()
    img = np.ones((1200, 1000, 3), dtype=np.uint8) * 255

    bundles_dir = str(tmp_path / "bundles")
    save_page_bundle(doc, img, bundles_dir, image_ext=".jpg")
    manifest_p = write_manifest_csv([doc], str(tmp_path / "bundles" / "manifest.csv"))
    assert os.path.exists(manifest_p)

    # Audit against itself -> 1.0 IoU, 0.0 CER, 1.0 Field F1, Accept
    auditor = QAAuditor(iou_thresh=0.5)
    records, summary = auditor.audit_bundles(bundles_dir, bundles_dir)
    assert summary.total_pages == 1
    assert summary.accepted_pages == 1
    assert summary.batch_passed_95_gate is True
    assert summary.mean_line_iou == 1.0
    assert summary.mean_cer == 0.0
    assert summary.mean_field_f1 == 1.0

    # Export 6,000-image compatible YOLOv8 + VLM SFT datasets
    train_out = str(tmp_path / "train_export")
    exported = export_training_datasets(bundles_dir, train_out)
    assert os.path.exists(exported["yolo_yaml"])
    assert os.path.exists(exported["sft_train"])


def test_honest_strict_field_f1_checks_key_and_poly():
    import copy
    from doc_qa.extractor import DocumentExtractor

    gt_doc = _build_sample_doc()
    auditor = QAAuditor(iou_thresh=0.5)

    # 1. Exact match -> strict field_f1 = 1.0, value_only_field_f1 = 1.0
    rec_exact = auditor.audit_page(gt_doc, gt_doc=gt_doc)
    assert rec_exact.field_f1 == 1.0
    assert rec_exact.value_only_field_f1 == 1.0

    # 2. Wrong semantic key name (e.g. 'person_name' instead of 'applicant_name') -> strict F1 drops, value-only F1 stays 1.0
    wrong_key_doc = copy.deepcopy(gt_doc)
    wrong_key_doc.fields[0].key = "person_name"
    rec_wrong_key = auditor.audit_page(wrong_key_doc, gt_doc=gt_doc)
    assert rec_wrong_key.field_f1 == 0.5
    assert rec_wrong_key.value_only_field_f1 == 1.0

    # 3. Disjoint value_poly (IoU = 0.0 < 0.5) -> strict F1 drops, value-only F1 stays 1.0
    wrong_poly_doc = copy.deepcopy(gt_doc)
    wrong_poly_doc.fields[0].value_poly = [[10, 10], [50, 10], [50, 30], [10, 30]]
    rec_wrong_poly = auditor.audit_page(wrong_poly_doc, gt_doc=gt_doc)
    assert rec_wrong_poly.field_f1 == 0.5
    assert rec_wrong_poly.value_only_field_f1 == 1.0


def test_detrended_handwriting_classifier_ignores_camera_tilt():
    from doc_qa.extractor import DocumentExtractor

    ex = DocumentExtractor()
    dummy_gray = np.ones((200, 800), dtype=np.uint8) * 255

    # 1. Printed line tilted along a constant camera slope (y = 100 + 0.04 * x, height = 24)
    tilted_printed_boxes = [
        [100, int(100 + 0.04 * 100), 80, 24],
        [220, int(100 + 0.04 * 220), 90, 24],
        [350, int(100 + 0.04 * 350), 110, 24],
        [500, int(100 + 0.04 * 500), 95, 24],
    ]
    assert ex._classify_printed_vs_handwritten(dummy_gray, tilted_printed_boxes) == "printed"

    # 2. True erratic baseline jitter (alternating +10px / -10px off the trendline) -> handwritten
    jittery_hw_boxes = [
        [100, 100, 80, 24],
        [220, 114, 90, 24],
        [350, 94, 110, 24],
        [500, 115, 95, 24],
    ]
    assert ex._classify_printed_vs_handwritten(dummy_gray, jittery_hw_boxes) == "handwritten"


def test_word_boundary_keyword_matching_prevents_substring_false_hits():
    gen = DocumentGeneralizer()

    # Substrings like 'position' (contains 'pos'), 'first' (contains 'fir'), 'repay' (contains 'pay')
    # must NOT match short ASCII keywords ('pos', 'fir', 'pay').
    assert gen._keyword_matches("pos", "the applicant holds a senior position in the firm") is False
    assert gen._keyword_matches("fir", "this is the first paragraph of the letter") is False
    assert gen._keyword_matches("pay ", "they agreed to repay the loan") is False
    assert gen._keyword_matches("rx", "marxist theory of economics") is False

    # Genuine standalone keyword tokens and Indic script keywords must still match
    assert gen._keyword_matches("pos", "paid via pos terminal 42") is True
    assert gen._keyword_matches("rx", "rx: tab pantoprazole 40 mg") is True
    assert gen._keyword_matches("வருமானச் சான்றிதழ்", "இது வருமானச் சான்றிதழ் ஆகும்") is True


def test_wave2_schema_constrained_kve_span_subpoly_and_zero_dot_words():
    from doc_qa.extractor import DocumentExtractor

    ex = DocumentExtractor()

    # 1. Width-proportional alignment & fragment merging: N=5 visual fragments for M=2 tokens -> 2 merged boxes, 0 '·' words
    raw_boxes = [[10, 40, 10, 30], [42, 75, 10, 30], [78, 120, 10, 30], [140, 165, 10, 30], [168, 200, 10, 30]]
    merged_b, aligned_t = ex._align_tokens_and_boxes(["छगस्वावितविवि", "भिलाई"], raw_boxes)
    assert len(merged_b) == 2 and len(aligned_t) == 2
    assert "·" not in aligned_t and "" not in aligned_t
    assert aligned_t == ["छगस्वावितविवि", "भिलाई"]

    # 2. Span-aware _find_value_subpoly: repeated token ('Purpose') or delimiter ('/') in key prefix is excluded
    ln = LineItem(
        id="l1",
        poly=[[100, 50], [700, 50], [700, 80], [100, 80]],
        text="நோக்கம் / Purpose: கல்வி உதவித்தொகை / Scholarship",
        script="Taml",
        mode="printed",
        words=[
            WordItem(id="w1", poly=[[100, 50], [180, 50], [180, 80], [100, 80]], text="நோக்கம்"),
            WordItem(id="w2", poly=[[185, 50], [195, 50], [195, 80], [185, 80]], text="/"),
            WordItem(id="w3", poly=[[200, 50], [280, 50], [280, 80], [200, 80]], text="Purpose:"),
            WordItem(id="w4", poly=[[300, 50], [380, 50], [380, 80], [300, 80]], text="கல்வி"),
            WordItem(id="w5", poly=[[390, 50], [540, 50], [540, 80], [390, 80]], text="உதவித்தொகை"),
            WordItem(id="w6", poly=[[545, 50], [555, 50], [555, 80], [545, 80]], text="/"),
            WordItem(id="w7", poly=[[560, 50], [700, 50], [700, 80], [560, 80]], text="Scholarship"),
        ],
    )
    subpoly = ex._find_value_subpoly(ln, "கல்வி உதவித்தொகை / Scholarship", val_start_char=19)
    # Must start at w4 (x=300), NOT w2 (x=185) or w1 (x=100)
    assert min(p[0] for p in subpoly) == 300

    # 3. Schema-constrained KVE: suppresses unregistered 'pincode'/'email' on gst_tax_invoice,
    # maps 'Invoice Date:' -> 'invoice_date', 'Ack Date:' -> 'ack_date', and links checkboxes to adjacent labels
    inv_lines = [
        LineItem(
            id="l1",
            poly=[[50, 100], [600, 100], [600, 125], [50, 125]],
            text="Pune 411037 Email: billing@sahyadri.in Ack Date: 14-10-2026 Invoice Date: 15-10-2026",
            script="Latn",
            mode="printed",
            words=[
                WordItem(id="w1", poly=[[50, 100], [140, 100], [140, 125], [50, 125]], text="411037"),
                WordItem(id="w2", poly=[[150, 100], [300, 100], [300, 125], [150, 125]], text="billing@sahyadri.in"),
                WordItem(id="w3", poly=[[310, 100], [380, 100], [380, 125], [310, 125]], text="Ack Date:"),
                WordItem(id="w4", poly=[[385, 100], [450, 100], [450, 125], [385, 125]], text="14-10-2026"),
                WordItem(id="w5", poly=[[460, 100], [530, 100], [530, 125], [460, 125]], text="Invoice Date:"),
                WordItem(id="w6", poly=[[535, 100], [600, 100], [600, 125], [535, 125]], text="15-10-2026"),
            ],
        )
    ]
    flds_inv = ex._extract_kv_fields(inv_lines, [], [], doc_type="gst_tax_invoice", vlm_fields=[])
    keys_inv = [f.key for f in flds_inv]
    assert "pincode" not in keys_inv and "email" not in keys_inv and "document_date" not in keys_inv
    assert "ack_date" in keys_inv and "invoice_date" in keys_inv

    lr_lines = [
        LineItem(
            id="l_cb",
            poly=[[50, 500], [450, 500], [450, 525], [50, 525]],
            text="Freight: Paid To Pay",
            script="Latn",
            mode="printed",
            words=[
                WordItem(id="wc1", poly=[[50, 500], [140, 500], [140, 525], [50, 525]], text="Freight: Paid"),
                WordItem(id="wc2", poly=[[200, 500], [260, 500], [260, 525], [200, 525]], text="To Pay"),
            ],
        )
    ]
    cbs = [
        {"poly": [[150, 500], [172, 500], [172, 522], [150, 522]], "state": "unchecked"},
        {"poly": [[270, 500], [292, 500], [292, 522], [270, 522]], "state": "checked"},
    ]
    flds_lr = ex._extract_kv_fields(lr_lines, [], cbs, doc_type="consignment_note", vlm_fields=[])
    cb_map = {f.key: (f.state, f.key_lines) for f in flds_lr}
    assert cb_map.get("freight_terms.paid") == ("unchecked", ["l_cb"])
    assert cb_map.get("freight_terms.to_pay") == ("checked", ["l_cb"])


def test_wave3_deskew_roundtrip_adaptive_shrink_strikethrough_and_qa_normalizer(tmp_path):
    import copy
    from doc_qa.preprocess import (
        deskew_image,
        preprocess_document,
        proc_box_to_orig_poly,
        proc_poly_to_orig_poly,
        orig_poly_to_proc_poly,
    )
    from doc_qa.extractor import DocumentExtractor

    # 1. Deskew activation (0.5 <= abs(angle) <= 15.0) & round-trip coordinate inversion
    canvas = np.ones((600, 800, 3), dtype=np.uint8) * 255
    for y_base in (140, 220, 300, 380):
        pts = np.array(
            [[120, y_base], [640, y_base + 18], [640, y_base + 34], [120, y_base + 16]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], (25, 25, 25))
    skew_img_path = str(tmp_path / "skewed_test.jpg")
    cv2.imwrite(skew_img_path, canvas)

    _, _, meta = preprocess_document(skew_img_path)
    assert 0.5 <= abs(meta["skew_angle"]) <= 15.0

    # Round-trip test: proc_box -> orig_poly -> proc_poly -> orig_poly
    proc_box = [150, 200, 240, 28]
    orig_poly = proc_box_to_orig_poly(proc_box, meta, img_w=800, img_h=600)
    back_to_proc = orig_poly_to_proc_poly(orig_poly, meta)
    roundtrip_orig = proc_poly_to_orig_poly(back_to_proc, meta, img_w=800, img_h=600)
    for (x1, y1), (x2, y2) in zip(orig_poly, roundtrip_orig):
        assert abs(x1 - x2) <= 2 and abs(y1 - y2) <= 2

    # 2. Adaptive ink shrinking & sub-matra guard in _tight_shrink_hbox
    ex = DocumentExtractor()
    blank_gray = np.ones((100, 200), dtype=np.uint8) * 252
    assert ex._tight_shrink_hbox(blank_gray, [10, 190, 10, 90]) is None

    # Faint stroke (intensity 210, above old hardcoded 195) + sub-matra in bottom 22%
    faint_gray = np.ones((80, 160), dtype=np.uint8) * 250
    faint_gray[22:45, 30:130] = 208
    # Draw a wide bottom stroke at y=50..53 (inside bottom 22% of box y=15..56)
    faint_gray[50:53, 32:128] = 150
    sh_deva = ex._tight_shrink_hbox(faint_gray, [20, 140, 15, 56], script_hint="hin+eng")
    sh_latn = ex._tight_shrink_hbox(faint_gray, [20, 140, 15, 56], script_hint="eng")
    assert sh_deva is not None and sh_latn is not None
    # Sub-matra protection on Devanagari preserves bottom stroke (y2 >= 53)
    assert sh_deva[3] >= 53

    # 3. Script-aware strikethrough guard prevents false <del> on mis-OCR'd Latin token ("yaa", "GIA") on Deva/Beng line
    shiro_img = np.ones((60, 140), dtype=np.uint8) * 255
    shiro_img[25:27, 10:130] = 20  # Horizontal bar across mid-band
    assert ex._detect_strikethrough_in_box(shiro_img, [5, 10, 130, 32], word_text="yaa", script_hint="hin+eng Deva") is False
    assert ex._detect_strikethrough_in_box(shiro_img, [5, 10, 130, 32], word_text="GIA", script_hint="ben+eng Beng") is False
    assert ex._detect_strikethrough_in_box(shiro_img, [5, 10, 130, 32], word_text="x=-3", script_hint="eng Latn") is True

    # 4. QA Auditor: Unicode digit equivalence, <3 char substring guard, and PII placeholder matching
    auditor = QAAuditor(iou_thresh=0.5)
    gt_d = _build_sample_doc()
    gt_d.fields = [
        FieldItem(key="date", key_lines=["l1"], value_lines=["l1"], value="۲ نومبر ۲۰۲۶", value_poly=[[100, 100], [250, 100], [250, 140], [100, 140]]),
        FieldItem(key="patient_name", key_lines=["l2"], value_lines=["l2"], value="Mr. Arun Kumar", value_poly=[[100, 200], [320, 200], [320, 240], [100, 240]]),
        FieldItem(key="sex", key_lines=["l3"], value_lines=["l3"], value="M", value_poly=[[400, 200], [430, 200], [430, 240], [400, 240]]),
    ]
    pr_d = copy.deepcopy(gt_d)
    pr_d.fields[0].value = "٢ نومبر ٢٠٢٦"  # Arabic-Indic digits vs Extended Arabic-Indic in GT
    pr_d.fields[1].value = "[PII_PERSON_NAME]"  # Redacted PII placeholder with matching key & poly
    assert auditor._compute_field_f1(pr_d, gt_d, strict=True) == 1.0


def test_wave4_deskewed_value_poly_left_photo_vertical_kv_and_table_qa():
    from doc_qa.extractor import DocumentExtractor
    from doc_qa.preprocess import detect_tables_and_remove_grid

    ex = DocumentExtractor()

    # 1. Deskewed value_poly: outlier punctuation top edge on tilted line must not shift short value token upward
    tilted_ln = LineItem(
        id="l5",
        poly=[[133, 253], [317, 257], [316, 279], [133, 275]],
        text="நாள் / Date: 18/09/2026",
        script="Taml",
        mode="printed",
        words=[
            WordItem(id="w22", poly=[[133, 262], [167, 263], [167, 273], [133, 272]], text="நாள்"),
            WordItem(id="w23", poly=[[172, 254], [178, 254], [178, 276], [172, 276]], text="/"),
            WordItem(id="w24", poly=[[180, 255], [219, 256], [219, 275], [180, 274]], text="Date:"),
            WordItem(id="w25", poly=[[223, 266], [316, 268], [316, 279], [223, 277]], text="18/09/2026"),
        ],
    )
    vp = ex._find_value_subpoly(tilted_ln, "18/09/2026", val_start_char=13)
    sx, sy = 1842.0 / 1172.0, 2515.0 / 1600.0
    scaled_vp = [[p[0] * sx, p[1] * sy] for p in vp]
    gt_issue_date = [[349, 418], [495, 422], [495, 451], [348, 447]]
    assert compute_polygon_iou(scaled_vp, gt_issue_date) >= 0.70

    # 2. Position-independent left-side photo detection + --redact-photos verification
    page_img = np.ones((900, 700, 3), dtype=np.uint8) * 255
    # Draw a framed ID portrait silhouette on the LEFT side (x=60..160, y=180..310)
    cv2.rectangle(page_img, (60, 180), (160, 310), (40, 40, 40), 2)
    cv2.circle(page_img, (110, 228), 22, (50, 50, 50), -1)  # Head
    cv2.ellipse(page_img, (110, 295), (38, 28), 0, 180, 360, (50, 50, 50), -1)  # Shoulders
    meta_id = {"scale": 1.0, "crop_offset_x": 0, "crop_offset_y": 0, "skew_angle": 0.0}
    marks = ex._detect_stamps_signatures_photos(page_img, page_img, meta_id, line_polys=[], qr_polys=[])
    photo_marks = [m for m in marks if m.type == "photo"]
    assert len(photo_marks) == 1
    assert min(p[0] for p in photo_marks[0].poly) < 100

    doc_with_left_photo = _build_sample_doc()
    doc_with_left_photo.marks = photo_marks
    _, red_photo_img, _ = redact_document(doc_with_left_photo, page_img, redact_photos=True, redact_signatures=False)
    assert int(red_photo_img[230, 110, 0]) < 30

    # 3. Multi-line vertical key-on-line-i / value-on-line-(i+1) linking ('Bill to' -> 'buyer_name')
    v_lines = [
        LineItem(
            id="l8",
            poly=[[66, 295], [117, 295], [117, 309], [66, 309]],
            text="Bill to",
            script="Latn",
            mode="printed",
            words=[WordItem(id="w1", poly=[[66, 295], [117, 295], [117, 309], [66, 309]], text="Bill to")],
        ),
        LineItem(
            id="l9",
            poly=[[574, 295], [833, 295], [833, 306], [574, 306]],
            text="Invoice No.: SAT/2026-27/0418",
            script="Latn",
            mode="printed",
            words=[WordItem(id="w2", poly=[[677, 295], [833, 295], [833, 306], [677, 306]], text="SAT/2026-27/0418")],
        ),
        LineItem(
            id="l10",
            poly=[[66, 320], [321, 320], [321, 334], [66, 334]],
            text="Krishna Food Products Pvt | td",
            script="Latn",
            mode="printed",
            words=[WordItem(id="w3", poly=[[66, 320], [321, 320], [321, 334], [66, 334]], text="Krishna Food Products Pvt Ltd")],
        ),
    ]
    v_fields = ex._extract_kv_fields(v_lines, [], [], doc_type="gst_tax_invoice", vlm_fields=[])
    buyer_f = next((f for f in v_fields if f.key == "buyer_name"), None)
    assert buyer_f is not None
    assert buyer_f.value == "Krishna Food Products Pvt Ltd"
    assert buyer_f.key_lines == ["l8"] and buyer_f.value_lines == ["l10"]

    # 4. Table grid 5px gap bridging & QAAuditor table structure scoring
    tbl_img = np.ones((300, 600, 3), dtype=np.uint8) * 255
    for y in (60, 120, 180):
        cv2.line(tbl_img, (50, y), (550, y), (20, 20, 20), 2)
    for x in (50, 220, 390, 550):
        cv2.line(tbl_img, (x, 60), (x, 180), (20, 20, 20), 2)
    # Introduce a 4px break in the internal vertical rule at x=220
    tbl_img[88:92, 218:223] = 255
    _, p_tables = detect_tables_and_remove_grid(tbl_img)
    assert len(p_tables) == 1 and p_tables[0]["n_cols"] == 3 and p_tables[0]["n_rows"] == 2

    auditor = QAAuditor(iou_thresh=0.5)
    sample_doc = _build_sample_doc()
    rec_tbl = auditor.audit_page(sample_doc, gt_doc=sample_doc)
    assert rec_tbl.table_cell_iou == 1.0 and rec_tbl.table_structure_f1 == 1.0


def test_wave5_delivery_pii_masks_wrapped_names_and_plausibility_guards():
    from doc_qa.validators import normalize_amount_value, is_plausible_date

    # 1. Alphanumeric OCR noise in numeric fields must NOT silently truncate to 2.0
    assert normalize_amount_value("2F,500/") is None
    ok_f, norm_f, _ = validate_field("freight", "2F,500/")
    assert ok_f is False and norm_f is None

    # 2. Date plausibility rejects OCR year hallucinations (2098-10-14)
    assert is_plausible_date("2098-10-14") is False
    ok_d, norm_d, _ = validate_field("invoice_date", "14-10-2098")
    assert ok_d is False and norm_d == "2098-10-14"

    # 3. Period-separated street address (`Plot B-22. MIDC Ambad. Nashik 422010`) is redacted as [PII_ADDRESS]
    sp_addr = detect_pii("Plot B-22. MIDC Ambad. Nashik 422010")
    assert any(s["type"] == "pii_address" for s in sp_addr)

    # 4. Ink-snapped PII redaction & wrapped honorific continuation (`திரு. ரா.` -> `செந்தில்குமார்,`)
    img = np.ones((300, 600, 3), dtype=np.uint8) * 255
    # Draw simulated ink at y=40..68 (lower than word box y=40..56) for doctor name
    cv2.rectangle(img, (150, 40), (320, 68), (30, 30, 30), -1)
    # Draw wrapped Tamil name ink on next line at y=102..120
    cv2.rectangle(img, (40, 102), (160, 120), (30, 30, 30), -1)

    doc = _build_sample_doc()
    doc.fields = [
        FieldItem(key="invoice_date", key_lines=["l1"], value_lines=["l1"], value="14-10-2098", normalised="2098-10-14", value_poly=[[50, 10], [150, 10], [150, 30], [50, 30]]),
        FieldItem(key="grand_total", key_lines=["l1"], value_lines=["l1"], value="2F,500/", normalised=None, value_poly=[[200, 10], [280, 10], [280, 30], [200, 30]]),
    ]
    doc.lines = [
        LineItem(
            id="l1",
            poly=[[40, 40], [320, 40], [320, 58], [40, 58]],
            text="Dr. Nandini Rao",
            script="Latn",
            mode="printed",
            words=[
                WordItem(id="w1", poly=[[40, 40], [90, 40], [90, 56], [40, 56]], text="Dr."),
                WordItem(id="w2", poly=[[150, 40], [320, 40], [320, 56], [150, 56]], text="Nandini Rao"),
            ],
        ),
        LineItem(
            id="l2",
            poly=[[40, 75], [400, 75], [400, 95], [40, 95]],
            text="வசிக்கும் திரு. ரா.",
            script="Taml",
            mode="printed",
            words=[
                WordItem(id="w3", poly=[[40, 75], [200, 75], [200, 95], [40, 95]], text="வசிக்கும்"),
                WordItem(id="w4", poly=[[210, 75], [260, 75], [260, 95], [210, 95]], text="திரு."),
                WordItem(id="w5", poly=[[270, 75], [320, 75], [320, 95], [270, 95]], text="ரா."),
            ],
        ),
        LineItem(
            id="l3",
            poly=[[40, 102], [350, 102], [350, 120], [40, 120]],
            text="செந்தில்குமார், த/பெ. ராமசாமி",
            script="Taml",
            mode="printed",
            words=[
                WordItem(id="w6", poly=[[40, 102], [160, 102], [160, 120], [40, 120]], text="செந்தில்குமார்,"),
                WordItem(id="w7", poly=[[170, 102], [230, 102], [230, 120], [170, 120]], text="த/பெ."),
                WordItem(id="w8", poly=[[240, 102], [350, 102], [350, 120], [240, 120]], text="ராமசாமி"),
            ],
        ),
    ]
    red_doc, red_img, _ = redact_document(doc, img)
    # Bottom of Dr. Nandini Rao (y=66) must be blacked out by ink snapping
    assert int(red_img[66, 200, 0]) < 30
    # Wrapped name on l3 (`செந்தில்குமார்,`) must be redacted in text and image pixels
    assert red_doc.lines[2].text.startswith("[PII_PERSON_NAME],")
    assert int(red_img[110, 100, 0]) < 30

    auditor = QAAuditor(iou_thresh=0.5)
    rec = auditor.audit_page(red_doc)
    notes_str = " ".join(rec.minor_notes)
    assert "2098-10-14" in notes_str
    assert "2F,500/" in notes_str


def test_option_b_orientation_roundtrip_and_currency_normalizer(tmp_path):
    from doc_qa.preprocess import (
        detect_page_orientation,
        preprocess_document,
        proc_box_to_orig_poly,
        proc_poly_to_orig_poly,
        orig_poly_to_proc_poly,
    )
    from doc_qa.validators import normalize_amount_value

    # 1. Currency normalizer strips Tamil 'ரூ.' and 'Rs.' while keeping '2F,500/' as None
    assert normalize_amount_value("ரூ. 1,20,000/") == 120000.0
    assert normalize_amount_value("ரூ. 1,20,000/-") == 120000.0
    assert normalize_amount_value("Rs. 1,20,000/-") == 120000.0
    assert normalize_amount_value("2F,500/") is None

    # 2. 90-degree rotated page detection & coordinate round-trip back to original image space
    upright = np.ones((800, 600, 3), dtype=np.uint8) * 255
    for y_row in (120, 180, 240, 300, 360):
        cv2.rectangle(upright, (80, y_row), (520, y_row + 16), (20, 20, 20), -1)
    # Rotate 90 CCW (so 90 CW is needed to restore upright)
    rot_ccw = cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)
    rot_path = str(tmp_path / "rotated_90.jpg")
    cv2.imwrite(rot_path, rot_ccw)

    detected_ori = detect_page_orientation(rot_ccw)
    assert detected_ori in (90, 270)

    _, orig_loaded, meta = preprocess_document(rot_path)
    assert meta["orientation"] in (90, 270)
    assert orig_loaded.shape[:2] == (600, 800)

    p_box = [100, 140, 220, 24]
    orig_poly = proc_box_to_orig_poly(p_box, meta, img_w=800, img_h=600)
    proc_back = orig_poly_to_proc_poly(orig_poly, meta)
    orig_rt = proc_poly_to_orig_poly(proc_back, meta, img_w=800, img_h=600)
    for (x1, y1), (x2, y2) in zip(orig_poly, orig_rt):
        assert abs(x1 - x2) <= 2 and abs(y1 - y2) <= 2


def test_option_b_multirow_invoice_rx_court_kve_and_short_handwriting():
    from doc_qa.extractor import DocumentExtractor

    ex = DocumentExtractor()

    # 1. Multi-row GST invoice items[0..2] extraction
    inv_lines = [
        LineItem(id="l16", poly=[[137, 437], [310, 437], [310, 452], [137, 452]], text="Description of Goods", words=[WordItem(id="w1", poly=[[137, 437], [310, 437], [310, 452], [137, 452]], text="Description")]),
        LineItem(id="l17", poly=[[372, 437], [408, 437], [408, 449], [372, 449]], text="HSN", words=[WordItem(id="w2", poly=[[372, 437], [408, 437], [408, 449], [372, 449]], text="HSN")]),
        LineItem(id="l18", poly=[[438, 437], [467, 437], [467, 448], [438, 448]], text="Qty", words=[WordItem(id="w3", poly=[[438, 437], [467, 437], [467, 448], [438, 448]], text="Qty")]),
        LineItem(id="l19", poly=[[498, 437], [561, 437], [561, 452], [498, 452]], text="Rate", words=[WordItem(id="w4", poly=[[498, 437], [561, 437], [561, 452], [498, 452]], text="Rate")]),
        LineItem(id="l20", poly=[[580, 437], [716, 437], [716, 452], [580, 452]], text="Taxable Value", words=[WordItem(id="w5", poly=[[580, 437], [716, 437], [716, 452], [580, 452]], text="Taxable")]),
        LineItem(id="l25", poly=[[91, 470], [349, 470], [349, 488], [91, 488]], text="Toor Dal, 1 kg", words=[WordItem(id="w6", poly=[[91, 470], [349, 470], [349, 488], [91, 488]], text="Toor Dal, 1 kg")]),
        LineItem(id="l26", poly=[[370, 470], [408, 470], [408, 482], [370, 482]], text="0713", words=[WordItem(id="w7", poly=[[370, 470], [408, 470], [408, 482], [370, 482]], text="0713")]),
        LineItem(id="l27", poly=[[427, 470], [479, 470], [479, 488], [427, 488]], text="400 kg", words=[WordItem(id="w8", poly=[[427, 470], [479, 470], [479, 488], [427, 488]], text="400 kg")]),
        LineItem(id="l28", poly=[[512, 470], [564, 470], [564, 482], [512, 482]], text="112.00", words=[WordItem(id="w9", poly=[[512, 470], [564, 470], [564, 482], [512, 482]], text="112.00")]),
        LineItem(id="l29", poly=[[641, 470], [718, 470], [718, 482], [641, 482]], text="44,800.00", words=[WordItem(id="w10", poly=[[641, 470], [718, 470], [718, 482], [641, 482]], text="44,800.00")]),
        LineItem(id="l35", poly=[[92, 502], [288, 502], [288, 521], [92, 521]], text="Basmati Rice, 25 kg", words=[WordItem(id="w11", poly=[[92, 502], [288, 502], [288, 521], [92, 521]], text="Basmati Rice, 25 kg")]),
        LineItem(id="l36", poly=[[370, 503], [408, 503], [408, 512], [370, 512]], text="1006", words=[WordItem(id="w12", poly=[[370, 503], [408, 503], [408, 512], [370, 512]], text="1006")]),
        LineItem(id="l37", poly=[[426, 503], [480, 503], [480, 521], [426, 521]], text="40 bag", words=[WordItem(id="w13", poly=[[426, 503], [480, 503], [480, 521], [426, 521]], text="40 bag")]),
        LineItem(id="l38", poly=[[498, 503], [564, 503], [564, 514], [498, 514]], text="1,850.00", words=[WordItem(id="w14", poly=[[498, 503], [564, 503], [564, 514], [498, 514]], text="1,850.00")]),
        LineItem(id="l39", poly=[[641, 503], [718, 503], [718, 514], [641, 514]], text="74,000.00", words=[WordItem(id="w15", poly=[[641, 503], [718, 503], [718, 514], [641, 514]], text="74,000.00")]),
    ]
    inv_tbl = TableItem(
        id="t1",
        region="r1",
        n_rows=3,
        n_cols=5,
        cells=[
            TableCell(row=0, col=0, header=True, poly=[[90, 430], [350, 430], [350, 455], [90, 455]], lines=["l16"]),
            TableCell(row=0, col=1, header=True, poly=[[360, 430], [415, 430], [415, 455], [360, 455]], lines=["l17"]),
            TableCell(row=0, col=2, header=True, poly=[[420, 430], [485, 430], [485, 455], [420, 455]], lines=["l18"]),
            TableCell(row=0, col=3, header=True, poly=[[490, 430], [570, 430], [570, 455], [490, 455]], lines=["l19"]),
            TableCell(row=0, col=4, header=True, poly=[[575, 430], [725, 430], [725, 455], [575, 455]], lines=["l20"]),
            TableCell(row=1, col=0, poly=[[90, 465], [350, 465], [350, 495], [90, 495]], lines=["l25"]),
            TableCell(row=1, col=1, poly=[[360, 465], [415, 465], [415, 495], [360, 495]], lines=["l26"]),
            TableCell(row=1, col=2, poly=[[420, 465], [485, 465], [485, 495], [420, 495]], lines=["l27"]),
            TableCell(row=1, col=3, poly=[[490, 465], [570, 465], [570, 495], [490, 495]], lines=["l28"]),
            TableCell(row=1, col=4, poly=[[575, 465], [725, 465], [725, 495], [575, 495]], lines=["l29"]),
            TableCell(row=2, col=0, poly=[[90, 500], [350, 500], [350, 525], [90, 525]], lines=["l35"]),
            TableCell(row=2, col=1, poly=[[360, 500], [415, 500], [415, 525], [360, 525]], lines=["l36"]),
            TableCell(row=2, col=2, poly=[[420, 500], [485, 500], [485, 525], [420, 525]], lines=["l37"]),
            TableCell(row=2, col=3, poly=[[490, 500], [570, 500], [570, 525], [490, 525]], lines=["l38"]),
            TableCell(row=2, col=4, poly=[[575, 500], [725, 500], [725, 525], [575, 525]], lines=["l39"]),
        ],
    )
    inv_flds = {f.key: f.value for f in ex._extract_kv_fields(inv_lines, [inv_tbl], [], doc_type="gst_tax_invoice", vlm_fields=[])}
    assert inv_flds.get("items[0].hsn") == "0713"
    assert inv_flds.get("items[1].description") == "Basmati Rice, 25 kg"
    assert inv_flds.get("items[1].hsn") == "1006"
    assert inv_flds.get("items[1].taxable_value") == "74,000.00"

    # 2. Prescription meds[0..1] extraction
    rx_lines = [
        LineItem(id="l1", poly=[[102, 108], [339, 112], [339, 130], [102, 126]], text="Dr. Nandini Rao", words=[WordItem(id="wr1", poly=[[102, 108], [339, 112], [339, 130], [102, 126]], text="Dr. Nandini Rao")]),
        LineItem(
            id="l9",
            poly=[[155, 453], [940, 473], [939, 510], [154, 490]],
            text="1. Tab. Pantoprazole 40 mg — 1-0-0 before food x 7 days",
            words=[
                WordItem(id="wr2", poly=[[180, 453], [540, 463], [540, 500], [180, 490]], text="Tab. Pantoprazole 40 mg"),
                WordItem(id="wr3", poly=[[585, 464], [815, 470], [815, 505], [585, 499]], text="1-0-0 before food"),
                WordItem(id="wr4", poly=[[825, 470], [940, 473], [939, 510], [825, 506]], text="x 7 days"),
            ],
        ),
    ]
    rx_flds = {f.key: f.value for f in ex._extract_kv_fields(rx_lines, [], [], doc_type="prescription", vlm_fields=[])}
    assert rx_flds.get("doctor_name") == "Dr. Nandini Rao"
    assert rx_flds.get("meds[0].name") == "Tab. Pantoprazole 40 mg"
    assert rx_flds.get("meds[0].frequency") == "1-0-0 before food"
    assert rx_flds.get("meds[0].duration") == "x 7 days"

    # 3. Short 1-2 word handwritten line classification (score fraction '4/4' & variable-stroke handwritten word)
    hw_canvas = np.ones((80, 200), dtype=np.uint8) * 255
    cv2.line(hw_canvas, (25, 55), (45, 20), 20, 2)
    cv2.line(hw_canvas, (45, 20), (65, 58), 20, 5)
    cv2.line(hw_canvas, (85, 60), (110, 18), 20, 1)
    assert ex._classify_printed_vs_handwritten(hw_canvas, [[20, 15, 100, 48]], ocr_conf=62.0, line_text="4/4") == "handwritten"


def test_option_b_coco_and_pascal_voc_exporters_and_zero_overlay_on_pii(tmp_path):
    import xml.etree.ElementTree as ET
    from doc_qa.exporters import export_coco_json, export_pascal_voc_xml
    from doc_qa.visualize import render_overlay

    doc = _build_sample_doc()
    white_img = np.ones((1200, 1000, 3), dtype=np.uint8) * 255
    red_doc, red_img, _ = redact_document(doc, white_img, redact_photos=True, redact_signatures=False)

    # 1. Zero overlay drawn on blacked-out PII masks
    ov_path = str(tmp_path / "redacted_overlay.png")
    render_overlay(red_img, red_doc, ov_path)
    ov_img = cv2.imread(ov_path)
    # Photo region [780..920, 100..260] and Applicant Name [250..520, 120..155] must stay solid dark (15, 15, 15) with no colored borders
    assert np.all(ov_img[125:150, 260:510] <= 20)
    assert np.all(ov_img[110:250, 790:910] <= 20)

    # 2. COCO JSON export validation
    coco_path = str(tmp_path / "coco_annotations.json")
    coco = export_coco_json([red_doc], coco_path)
    assert os.path.exists(coco_path)
    assert len(coco["images"]) == 1
    assert len(coco["categories"]) >= 15
    assert len(coco["annotations"]) > 0
    for ann in coco["annotations"]:
        assert len(ann["bbox"]) == 4 and ann["bbox"][2] >= 1 and ann["bbox"][3] >= 1
        assert len(ann["segmentation"][0]) == 8
        assert "layer" in ann["attributes"]

    # 3. Pascal VOC XML export validation
    voc_dir = str(tmp_path / "voc")
    xml_files = export_pascal_voc_xml([red_doc], voc_dir)
    assert len(xml_files) == 1 and os.path.exists(xml_files[0])
    tree = ET.parse(xml_files[0])
    root = tree.getroot()
    assert root.tag == "annotation"
    assert root.findtext("page_id") == red_doc.page_id
    objs = root.findall("object")
    assert len(objs) >= len(red_doc.regions) + len(red_doc.fields)
    for obj in objs:
        bb = obj.find("bndbox")
        assert bb is not None
        assert int(bb.findtext("xmax")) > int(bb.findtext("xmin"))
        assert int(bb.findtext("ymax")) > int(bb.findtext("ymin"))

