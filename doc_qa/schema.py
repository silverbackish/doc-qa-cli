from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field

# ============================================================================
# Doc-QA OCR & Document Extraction Spec v0.1 (`doc-qa-kve/0.1`)
# ============================================================================

Polygon4Pt = List[List[int]]  # [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]


class ImageInfo(BaseModel):
    file: str
    width: int
    height: int


class DocumentMeta(BaseModel):
    family: str = Field(..., description="Canonical family e.g. 'F07 Invoices, bills and receipts'")
    doc_type: str = Field(..., description="Canonical doc_type e.g. 'gst_tax_invoice'")
    languages: List[str] = Field(default_factory=lambda: ["en"], description="ISO 639-1 codes: en, hi, mr, bn, ta, te, ur, es, fr, etc.")
    scripts: List[str] = Field(default_factory=lambda: ["Latn"], description="ISO 15924 codes: Latn, Deva, Beng, Taml, Telu, Arab")
    state: Optional[str] = "NA"
    era: str = "2016-2026"
    print_tech: List[str] = Field(default_factory=lambda: ["laser"])
    capture: str = "scan"
    orientation: int = 0
    quality_flags: List[str] = Field(default_factory=list)
    density: Literal["light", "standard", "dense"] = "standard"
    unit: Literal["U1", "U2", "U3"] = "U3"
    source: str = "customer_upload"
    pii: str = "unredacted"
    consent_id: Optional[str] = None


class WordItem(BaseModel):
    id: str
    poly: Polygon4Pt
    text: str


class LineItem(BaseModel):
    id: str
    poly: Polygon4Pt
    text: str
    script: str = "Latn"
    mode: Literal["printed", "handwritten"] = "printed"
    words: List[WordItem] = Field(default_factory=list)


RegionType = Literal[
    "title",
    "header",
    "paragraph",
    "table",
    "form_field",
    "formula",
    "list",
    "footer",
    "margin_note",
    "page_number",
    "caption",
    "qr",
    "stamp",
    "signature",
    "photo",
]


class RegionItem(BaseModel):
    id: str
    type: RegionType
    poly: Polygon4Pt
    lines: List[str] = Field(default_factory=list)
    order: Optional[int] = None
    latex: Optional[str] = None


class TableCell(BaseModel):
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    header: bool = False
    poly: Polygon4Pt
    lines: List[str] = Field(default_factory=list)


class TableItem(BaseModel):
    id: str
    region: str
    n_rows: int
    n_cols: int
    cells: List[TableCell] = Field(default_factory=list)


class FieldItem(BaseModel):
    key: str
    key_lines: List[str] = Field(default_factory=list)
    value_lines: List[str] = Field(default_factory=list)
    value: Optional[str] = None
    normalised: Optional[Any] = None
    state: Literal["filled", "blank", "checked", "unchecked"] = "filled"
    value_poly: Polygon4Pt


class MarkItem(BaseModel):
    type: Literal["qr", "stamp", "signature", "photo"]
    poly: Polygon4Pt
    over_text: bool = False
    decoded: Optional[str] = None
    text: Optional[str] = None


class PageDocument(BaseModel):
    schema_version: str = Field("doc-qa-kve/0.1", alias="schema")
    page_id: str
    doc_id: str
    page_no: int = 1
    image: ImageInfo
    meta: DocumentMeta
    lines: List[LineItem] = Field(default_factory=list)
    regions: List[RegionItem] = Field(default_factory=list)
    tables: List[TableItem] = Field(default_factory=list)
    fields: List[FieldItem] = Field(default_factory=list)
    marks: List[MarkItem] = Field(default_factory=list)

    model_config = {
        "populate_by_name": True,
    }

    def to_doc_dict(self) -> Dict[str, Any]:
        """Serializes to exact doc-qa-kve/0.1 JSON dictionary omitting optional None keys cleanly."""
        raw = self.model_dump(by_alias=True)
        for r in raw.get("regions", []):
            if r.get("latex") is None:
                r.pop("latex", None)
        for m in raw.get("marks", []):
            if m.get("decoded") is None:
                m.pop("decoded", None)
            if m.get("text") is None:
                m.pop("text", None)
        return raw


# ============================================================================
# Generalization, PII Audit & Karmyug QA Rubric Schemas
# ============================================================================

class FileMappingRecord(BaseModel):
    original_file: str
    submitted_hint: Optional[str] = None
    page_id: str
    verified_family: str
    verified_doc_type: str
    languages: List[str] = Field(default_factory=list)
    scripts: List[str] = Field(default_factory=list)
    unit: str = "U3"
    was_reclassified: bool = False
    confidence: float = 1.0
    classification_reason: str = ""


class PIISpanRecord(BaseModel):
    page_id: str
    pii_type: str
    source_layer: Literal["line_word", "kv_field", "qr_decoded", "visual_mark"]
    element_id: str
    original_preview: str = Field(..., description="Masked preview for audit safety")
    replacement_tag: str
    poly: Optional[Polygon4Pt] = None


class QARecord(BaseModel):
    page_id: str
    file_name: str
    doc_type: str = "unknown"
    outcome: Literal["Accept", "Rework", "Reject"] = "Accept"
    schema_valid: bool = True
    hierarchy_valid: bool = True
    zero_tolerance_pii_leak: bool = False
    reclassified_from_customer_hint: bool = False
    line_iou: Optional[float] = None
    word_iou: Optional[float] = None
    line_precision: Optional[float] = None
    line_recall: Optional[float] = None
    cer: Optional[float] = None
    wer: Optional[float] = None
    field_f1: Optional[float] = None
    value_only_field_f1: Optional[float] = None
    table_cell_iou: Optional[float] = None
    table_structure_f1: Optional[float] = None
    failure_reasons: List[str] = Field(default_factory=list)
    minor_notes: List[str] = Field(default_factory=list)


class BatchAuditSummary(BaseModel):
    total_pages: int = 0
    accepted_pages: int = 0
    rework_pages: int = 0
    rejected_pages: int = 0
    acceptance_rate: float = 0.0
    batch_passed_95_gate: bool = False
    zero_tolerance_pii_violations: int = 0
    reclassified_documents: int = 0
    total_lines_evaluated: int = 0
    total_words_evaluated: int = 0
    total_fields_evaluated: int = 0
    mean_line_iou: float = 0.0
    mean_word_iou: float = 0.0
    mean_line_precision: float = 0.0
    mean_line_recall: float = 0.0
    mean_cer: float = 0.0
    mean_wer: float = 0.0
    mean_field_f1: float = 0.0
    mean_table_cell_iou: float = 0.0
    mean_table_structure_f1: float = 0.0
    rework_page_ids: List[str] = Field(default_factory=list)
    rejected_page_ids: List[str] = Field(default_factory=list)
