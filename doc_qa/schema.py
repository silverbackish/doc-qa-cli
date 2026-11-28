from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

class CocoImage(BaseModel):
    id: int
    file_name: str
    width: int
    height: int
    license: Optional[int] = None
    date_captured: Optional[str] = None

class CocoCategory(BaseModel):
    id: int
    name: str = Field(..., description="Field type: amount_numeric, date_field, account_or_id_number, micr_code, tax_id, phone_number")
    supercategory: Optional[str] = "financial_document"

class CocoAnnotation(BaseModel):
    id: int
    image_id: int
    category_id: int
    bbox: List[float] = Field(..., description="[x, y, width, height] in pixel coordinates")
    area: float
    segmentation: Optional[List[List[float]]] = None
    iscrowd: int = 0
    score: Optional[float] = 1.0
    attributes: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Stores extracted text, confidence, regex_valid, ocr_confidence, etc."
    )

class CocoDataset(BaseModel):
    images: List[CocoImage] = Field(default_factory=list)
    annotations: List[CocoAnnotation] = Field(default_factory=list)
    categories: List[CocoCategory] = Field(
        default_factory=lambda: [
            {"id": 1, "name": "amount_numeric", "supercategory": "financial_document"},
            {"id": 2, "name": "date_field", "supercategory": "financial_document"},
            {"id": 3, "name": "account_or_id_number", "supercategory": "financial_document"},
            {"id": 4, "name": "micr_code", "supercategory": "financial_document"},
            {"id": 5, "name": "tax_id", "supercategory": "financial_document"},
            {"id": 6, "name": "phone_number", "supercategory": "financial_document"},
        ]
    )
    info: Optional[Dict[str, Any]] = Field(default_factory=dict)
    licenses: Optional[List[Dict[str, Any]]] = Field(default_factory=list)

class QARecord(BaseModel):
    image_id: int
    file_name: str
    field_name: str
    predicted_text: str = ""
    ground_truth_text: Optional[str] = ""
    det_confidence: float = 1.0
    ocr_confidence: float = 1.0
    regex_valid: bool = True
    failure_reasons: List[str] = Field(default_factory=list)
    iou: Optional[float] = None
    cer: Optional[float] = None
    status: str = Field("pass", description="pass, needs_human_review, flagged")

class BatchAuditSummary(BaseModel):
    total_images: int = 0
    total_fields: int = 0
    passed_count: int = 0
    needs_review_count: int = 0
    flagged_count: int = 0
    mean_iou: float = 0.0
    mean_cer: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    rejection_rate: float = 0.0
    flagged_image_ids: List[int] = Field(default_factory=list)
    anomaly_details: Dict[str, Any] = Field(default_factory=dict)
