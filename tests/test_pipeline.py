import pytest
import numpy as np
import os
import json
from doc_qa.preprocess import unscale_bbox, deskew_image
from doc_qa.validators import validate_field
from doc_qa.qa_audit import compute_iou, compute_cer, QAAuditor
from scripts.generate_synthetic_docs import generate_synthetic_dataset

def test_unscale_bbox():
    metadata = {"scale": 2.0}
    bbox = [100.0, 200.0, 50.0, 80.0]
    unscaled = unscale_bbox(bbox, metadata)
    assert unscaled == [50.0, 100.0, 25.0, 40.0]

def test_validators():
    # Amount numeric
    is_valid, val = validate_field("amount_numeric", "$1,234.56")
    assert is_valid is True
    assert val == 1234.56

    is_valid, val = validate_field("amount_numeric", "1080.00")
    assert is_valid is True
    assert val == 1080.00

    # Date field
    is_valid, val = validate_field("date_field", "25/12/2026")
    assert is_valid is True
    assert val == "2026-12-25"

    is_valid, val = validate_field("date_field", "32/13/2026")
    assert is_valid is False

    # Tax ID
    is_valid, val = validate_field("tax_id", "12-3456789")
    assert is_valid is True
    assert val == "12-3456789"

    # Phone number
    is_valid, val = validate_field("phone_number", "555-123-4567")
    assert is_valid is True
    assert val == "5551234567"

def test_iou_math():
    box1 = [0.0, 0.0, 10.0, 10.0]
    box2 = [0.0, 0.0, 10.0, 10.0]
    assert compute_iou(box1, box2) == 1.0

    box3 = [20.0, 20.0, 10.0, 10.0]
    assert compute_iou(box1, box3) == 0.0

def test_cer_math():
    ref = "1080"
    hyp = "1800"
    cer = compute_cer(ref, hyp)
    assert cer > 0.0

    assert compute_cer("1234", "1234") == 0.0

def test_end_to_end_pipeline(tmp_path):
    d_path = str(tmp_path / "data")
    gt_path, pred_path = generate_synthetic_dataset(d_path, num_docs=3)

    assert os.path.exists(gt_path)
    assert os.path.exists(pred_path)

    auditor = QAAuditor(iou_thresh=0.5)
    records, summary = auditor.audit_datasets(pred_path, gt_path)

    assert summary.total_images == 3
    assert summary.total_fields > 0
    assert isinstance(summary.mean_iou, float)
    assert isinstance(summary.mean_cer, float)
