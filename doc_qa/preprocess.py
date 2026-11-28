import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional

def deskew_image(image: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Detects document skew angle and corrects it using perspective or affine rotation.
    Returns: (deskewed_image, angle_degrees, transform_matrix)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Threshold to find document edges / text lines
    inv_gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inv_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    # Find coordinates of all non-zero pixels
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 10:
        # Not enough points, return original
        M_identity = np.eye(3, dtype=np.float32)
        return image, 0.0, M_identity

    # Find minimum area rectangle
    angle = 0.0
    try:
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        # Limit angle correction to reasonable range [-30, 30]
        if abs(angle) > 30.0 or abs(angle) < 0.2:
            angle = 0.0
    except Exception:
        angle = 0.0

    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    M_2d = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Convert to 3x3 homography / affine matrix
    M = np.eye(3, dtype=np.float32)
    M[:2, :] = M_2d

    rotated = cv2.warpAffine(image, M_2d, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle, M

def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) for thermal receipts and faded documents.
    """
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return enhanced
    else:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(image)

def preprocess_document(
    image_path: str,
    target_max_dim: int = 1600
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Full preprocessing pipeline:
    1. Load image
    2. Resize preserving aspect ratio (max dimension target_max_dim)
    3. Deskew
    4. Contrast enhancement (CLAHE)
    Returns: (processed_image, original_image, transform_metadata)
    """
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        raise ValueError(f"Could not load image at {image_path}")

    h_orig, w_orig = orig_img.shape[:2]

    # Scale preserving aspect ratio
    scale = 1.0
    if max(h_orig, w_orig) > target_max_dim:
        scale = target_max_dim / float(max(h_orig, w_orig))
        new_w = int(w_orig * scale)
        new_h = int(h_orig * scale)
        resized = cv2.resize(orig_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = orig_img.copy()

    # Deskew
    deskewed, angle, M_rot = deskew_image(resized)

    # Enhance contrast
    enhanced = enhance_contrast(deskewed)

    metadata = {
        "original_width": w_orig,
        "original_height": h_orig,
        "current_width": enhanced.shape[1],
        "current_height": enhanced.shape[0],
        "scale": scale,
        "skew_angle": angle,
        "rotation_matrix": M_rot.tolist()
    }

    return enhanced, orig_img, metadata

def unscale_bbox(bbox: list, metadata: Dict[str, Any]) -> list:
    """
    Maps bounding box [x, y, w, h] from current preprocessed/scaled coordinates back to original image coordinates.
    """
    scale = metadata.get("scale", 1.0)
    # If rotated or scaled, inverse transform can be applied. For simple scale & rotation around center:
    x, y, w, h = bbox

    # Undo scale first
    x_unscaled = x / scale
    y_unscaled = y / scale
    w_unscaled = w / scale
    h_unscaled = h / scale

    return [float(x_unscaled), float(y_unscaled), float(w_unscaled), float(h_unscaled)]
