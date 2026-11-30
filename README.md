# Doc-QA CLI (`doc-qa-cli` v0.2 — `doc-qa-kve/0.1`)

Offline-first, production-grade **multilingual document pre-labeling**, **content-driven document generalization (`F01–F24`)**, **structured table & key-value extraction (KVE)**, **Zero-Tolerance PII redaction**, and **quantitative QA auditing** pipeline engineered for the **Karmyug AI Document OCR (`doc-qa-kve/0.1`)** specification.

---

## 1. Overview

`doc-qa-cli` converts raw document scans, mobile photos, and born-digital pages into validated **4-tier hierarchical annotation bundles** without leaking sensitive PII:

1. **Tier 1 — Word & Line OCR (`lines` -> `words`)**: 4-point tilted/deskewed polygons, native Unicode text, ISO 15924 script tags (`Latn`, `Deva`, `Beng`, `Taml`, `Telu`, `Arab`), `<del>...</del>` strikethrough detection, and detrended + stroke-variance `"printed"` vs `"handwritten"` classification (with **`0` `"·"` dummy words**).
2. **Tier 2 — Layout Regions & Reading Order (`regions`)**: Compact reading-order blocks (`title`, `header`, `paragraph`, `table`, `form_field`, `formula`, `list`, `footer`, `page_number`) with 2-column vertical gutter sorting and LaTeX math (`$$ ... $$`).
3. **Tier 3 — Structured Tables & Visual Marks (`tables`, `marks`)**: Morphological ruling-line gap bridging + borderless table fallback (`row`, `col`, `rowspan`, `colspan`, `header`, `poly`, `lines`), plus QR decoding, official stamps/seals, multi-stroke handwritten signatures, and position-independent ID portrait photo detection.
4. **Tier 4 — Schema-Constrained Key-Value Entities (`fields`)**: Canonical key resolution against 19 document schemas (`DOC_TYPE_REGISTRY`), span-aware `value_poly` localization in deskewed coordinate space, multi-row invoice/prescription table extraction (`items[i].*`, `meds[i].*`), multi-line vertical `key -> value` linking, checkbox state linking (`checked`/`unchecked`), and multilingual numeral/date/currency normalization.

---

## 2. Key Capabilities & Supported Scripts

### Supported Scripts & Languages
| ISO 15924 Script | ISO 639-1 Languages | Script-Specific Engine Features |
| :--- | :--- | :--- |
| **`Latn`** | `en`, `es`, `fr` | Printed + handwritten English/Spanish/French forms, invoices, prescriptions, exam scripts, court orders |
| **`Deva`** | `hi`, `mr` | Sub-matra (`ु`, `ू`, `ृ`) & shirorekha preservation, Marathi `7/12` Satbara & Hindi government circulars |
| **`Beng`** | `bn` | Display-heading scaling, shirorekha-safe strikethrough guard, Bengali textbook/prose layout |
| **`Taml`** | `ta` | Bilingual Tamil/English certificates, `ரூ.` currency normalization, wrapped honorific name redaction |
| **`Arab`** | `ur` | Dedicated Nastaliq RTL line/word extractor, tilted line valley de-bleeding, below-signature authority recovery (`کمشنر`) |
| **`Telu` / Indic** | `te`, `kn`, `ml`, `gu`, `pa` | Full 10-script Unicode numeral translation (`INDIC_AND_ARABIC_DIGIT_MAP`) and script auto-detection |

### 19 Canonical Document Schemas (`F01–F24`)
- **Identity & Banking**: `identity_kyc_card` (`F01`), `account_opening_form` (`F02`), `bank_statement` (`F03`), `bank_cheque` (`F04`), `tax_return_filing` (`F05`), `salary_payslip` (`F06`)
- **Commerce & Logistics**: `gst_tax_invoice` (`F07`), `retail_receipt` (`F07`), `utility_bill` (`F08`), `consignment_note` (`F10`)
- **Clinical & Healthcare**: `hospital_final_bill` (`F13`), `prescription` (`F14`)
- **Land, Legal & Civic**: `record_of_rights_7_12` (`F16`), `court_order` (`F17`), `income_certificate` (`F18`), `public_notice` (`F19`)
- **Education & Publishing**: `answer_booklet_page` (`F20`), `book_page` (`F23`), `general_document` (`F24`)

---

## 3. Architecture & Pipeline Flow

```mermaid
flowchart LR
    A["Raw Image Scan / Photo"] --> B["Preprocess & Orientation\n(0/90/180/270 OSD + Deskew + Grid Strip)"]
    B --> C["Hybrid Spatial OCR & Marks\n(CRAFT + Tesseract/EasyOCR + QR/Stamp/Sig/Photo)"]
    C --> D["Content Generalizer & KVE\n(F01-F24 Auto-Classifier + Schema-Constrained Fields)"]
    D --> E["Zero-Tolerance PII Redactor\n(Ink-Snapped Blackout Masks + Text/QR/Biometric Redaction)"]
    E --> F["QA Gatekeeper\n(1-to-1 Hungarian 4-Pt IoU, CER/WER, Strict Field F1)"]
    F --> G["Multi-Format Exporters\n(doc-qa-kve/0.1 JSON, MD, Overlay PNG, COCO JSON, VOC XML, YOLOv8)"]
```

### Deliverable Bundle Structure (`redacted_delivery/`)
Each processed page emits a 3-file `doc-qa-kve/0.1` bundle plus batch-level standard exports:
- `<page_id>/<page_id>.jpg`: Ink-snapped PII-redacted document image (`[15, 15, 15]` solid masks).
- `<page_id>/<page_id>.json`: Validated `doc-qa-kve/0.1` hierarchy (`meta`, `lines`, `regions`, `tables`, `fields`, `marks`).
- `<page_id>/<page_id>.md`: Deterministic reading-order Markdown (`# Title`, HTML `<table>`, `$$ latex $$`, `<del>`).
- `<page_id>/<page_id>_overlay.png`: Box-only 5-color visual verification overlay (**Orange** = regions, **Green** = lines, **Blue** = words, **Magenta** = KV fields, **Red** = marks; zero boxes drawn over blacked-out PII masks).
- `coco_annotations.json`: Standard COCO JSON (`images`, `categories`, `annotations` with `[x, y, w, h]` `bbox`, 8-point `segmentation`, and `attributes` preserving `text`, `script`, `mode`, `kv_key`, and table cell `(row, col)`).
- `voc/<page_id>.xml`: Standard Pascal VOC XML (`<object>`, `<name>`, `<bndbox>` `xmin/ymin/xmax/ymax`, and `<attributes>`) for layout regions, marks, and KV fields.
- `manifest.csv`, `file_mapping.csv`, `pii_audit_log.jsonl`, `audit_summary.json`, `qa_records.json`, and `report.md`.

---

## 4. Quickstart Installation & CLI Usage

### Installation
```bash
pip install -r requirements.txt
# Optional editable CLI install:
pip install -e .[train,dev]
```
*(Requires system **Tesseract OCR** binary with `eng`, `hin`, `mar`, `ben`, `tam`, `urd` traineddata packs for offline multi-script recognition.)*

### 1. Pre-Label, Auto-Generalize, Redact & Export (`prelabel`)
```bash
# Offline run with biometric ID photo redaction enabled (emits doc-qa-kve/0.1 bundles + COCO JSON + Pascal VOC XML)
python main.py prelabel --input path/to/raw_images --out output_run --redact-photos

# Optional flags:
#   --redact-signatures         Also blackout handwritten signature polygons
#   --keep-unredacted           Save an internal unredacted backup folder alongside redacted_delivery/
#   --backend gemini            Pair local spatial geometry with Gemini Multimodal VLM (requires GEMINI_API_KEY)
```

### 2. Render 5-Color Verification Overlays (`visualize`)
```bash
python main.py visualize --input output_run/redacted_delivery --bundles output_run/redacted_delivery --out output_run/overlays
```

### 3. Run Hungarian 4-Pt Polygon & Zero-Tolerance PII Audit (`audit`)
```bash
# Self-audit + Zero-Tolerance PII leak verification
python main.py audit --pred output_run/redacted_delivery --check-pii

# Benchmark audit against a gold reference bundle directory
python main.py audit --pred output_run/redacted_delivery --gt path/to/gold_bundles --check-pii
```

### 4. Export Existing Bundles to COCO JSON & Pascal VOC XML (`export`)
```bash
python main.py export --bundles output_run/redacted_delivery --coco-out output_run/coco_annotations.json --voc-dir output_run/voc
```

### 5. Generate Quantitative QA Rubric Report (`report`)
```bash
python main.py report --audit-dir output_run --out output_run/report.md
```

### 6. Export YOLOv8 Layout/Marks & VLM SFT Datasets
```bash
python scripts/train_pipeline.py --bundles-dir output_run/redacted_delivery --out-dir training_build
```

### 7. Run Unit Test Suite (`pytest`)
```bash
python -m pytest -v
```

---

## 5. Verified Benchmark Summary

Evaluated across the 10-document multilingual benchmark batch (9 pages paired against `doc-qa-kve/0.1` gold references + 1 real customer scan across Hindi, Marathi, Tamil, Urdu, Bengali, and English):

| Metric | Verified Score | Notes |
| :--- | :---: | :--- |
| **Unit Test Suite (`pytest`)** | **`16 / 16` (`100%`)** | Covers deskew/orientation round-trip, KVE, PII masks, table QA, COCO & VOC exports |
| **Batch QA Acceptance Rate** | **`10 / 10 Accept` (`100%`)** | Passes the `>= 95%` Karmyug batch acceptance gate |
| **Zero-Tolerance PII Leaks** | **`0` leaks** | `100%` of Aadhaar, PAN, GSTIN, A/c, IFSC, Phone, QR IDs, Photos, and Names/Addresses masked |
| **Dummy `"·"` Words Emitted** | **`0` / `1,180` words** | Width-proportional alignment + Nastaliq valley subdivision |
| **Mean Strict `field_f1` (9 Gold Pages)** | **`0.8510`** | Requires exact canonical `key` + normalized `value` + `value_poly` 4-pt `IoU >= 0.50` |
| **Mean Value-Only `field_f1`** | **`0.8638`** | Within `0.0128` of strict `field_f1` |
| **Mean `table_cell_iou` (3 Table Pages)** | **`0.9054`** | Evaluated on `DOC_0004` (`0.9365`), `DOC_0005` (`0.8405`), and `DOC_0006` (`0.9392`) |
| **Mean `table_structure_f1`** | **`1.0000`** | `100%` topological `(row, col, rowspan, colspan)` match |
| **COCO & Pascal VOC Exports** | **`1,743` COCO anns / `253` VOC objs** | `10` images in `coco_annotations.json` + `10` XML files in `voc/` |

### Per-Document Benchmark Breakdown
| Page ID | `doc_type` | Scripts | QA Status | Strict `field_f1` | `table_cell_iou` | `table_struct_f1` | Words | `"·"` | PII Leaks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DOC_0001_public_notice` | `public_notice` | `Deva`, `Latn` | **Accept** | `N/A` *(Customer Scan)* | `N/A` | `N/A` | `153` | `0` | `0` |
| `DOC_0002_income_certificate` | `income_certificate` | `Taml`, `Latn` | **Accept** | `0.8000` | `N/A` | `N/A` | `105` | `0` | `0` |
| `DOC_0003_public_notice` | `public_notice` | `Arab` (Urdu) | **Accept** | **`1.0000`** | `N/A` | `N/A` | `49` | `0` | `0` |
| `DOC_0004_record_of_rights_7_12` | `record_of_rights_7_12` | `Deva` (Marathi) | **Accept** | `0.6957` | `0.9365` | `1.0000` | `123` | `0` | `0` |
| `DOC_0005_gst_tax_invoice` | `gst_tax_invoice` | `Latn` | **Accept** | **`0.8889`** | `0.8405` | `1.0000` | `191` | `0` | `0` |
| `DOC_0006_consignment_note` | `consignment_note` | `Latn` | **Accept** | `0.4444` | `0.9392` | `1.0000` | `115` | `0` | `0` |
| `DOC_0007_court_order` | `court_order` | `Latn` | **Accept** | **`1.0000`** | `N/A` | `N/A` | `186` | `0` | `0` |
| `DOC_0008_answer_booklet_page` | `answer_booklet_page` | `Latn` | **Accept** | **`0.8889`** | `N/A` | `N/A` | `64` | `0` | `0` |
| `DOC_0009_prescription` | `prescription` | `Latn` | **Accept** | **`0.9412`** | `N/A` | `N/A` | `96` | `0` | `0` |
| `DOC_0010_book_page` | `book_page` | `Beng` | **Accept** | **`1.0000`** | `N/A` | `N/A` | `98` | `0` | `0` |

---

## 6. Repository Layout

```text
├── doc_qa/
│   ├── __init__.py
│   ├── schema.py          # Pydantic v2 models for doc-qa-kve/0.1, PII logs, and QA records
│   ├── taxonomy.py        # 19 canonical doc_type schemas (F01-F24) & script detection ranges
│   ├── classifier.py      # Content-driven DocumentGeneralizer overriding untrusted filename hints
│   ├── preprocess.py      # 0/90/180/270 orientation OSD, watermark suppression, deskew & table grid extraction
│   ├── extractor.py       # Hybrid CRAFT + Tesseract/EasyOCR + Nastaliq Urdu + marks + schema-constrained KVE
│   ├── validators.py      # 10-script numeral normalizer, Verhoeff/Luhn checksums, ISO dates & currency parser
│   ├── pii.py             # Multi-layer text/field/QR/biometric PII redactor & ink-snapped blackout masks
│   ├── visualize.py       # Box-only 5-color overlay renderer with zero bleed over blacked-out PII masks
│   ├── exporters.py       # Standard COCO JSON (coco_annotations.json) & Pascal VOC XML (voc/*.xml) exporters
│   ├── compiler.py        # Reading-order Markdown compiler, bundle saver & manifest CSV writers
│   ├── qa_audit.py        # 1-to-1 Hungarian 4-pt polygon matcher, PII-aware CER/WER, Table QA & Field F1
│   ├── report.py          # Quantitative Markdown QA rubric report generator
│   └── cli.py             # Typer CLI entrypoints (prelabel, visualize, audit, export, report)
├── scripts/
│   ├── train_pipeline.py  # YOLOv8 layout/marks & Qwen2.5-VL LoRA SFT dataset converter
│   └── generate_indian_benchmark.py
├── tests/
│   └── test_pipeline.py   # 16 end-to-end unit tests
├── main.py                # CLI runner
├── pyproject.toml
└── requirements.txt
```
