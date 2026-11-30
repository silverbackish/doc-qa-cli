import datetime
import re
from typing import Tuple, Any, Optional

# ============================================================================
# Multilingual Numeral Translation Maps (Indic + Arabic-Indic / Urdu -> ASCII)
# ============================================================================

INDIC_AND_ARABIC_DIGIT_MAP = str.maketrans(
    "०१२३४५६७८९"   # Devanagari (Hindi, Marathi, Nepali)
    "০১২৩৪৫৬৭৮৯"   # Bengali / Assamese
    "௦௧௨௩௪௫௬௭௮௯"   # Tamil
    "౦౧౨౩౪౫౬౭౮౯"   # Telugu
    "೦೧೨೩೪೫೬೭೮೯"   # Kannada
    "൦൧൨൩൪൫൬൭൮൯"   # Malayalam
    "૦૧૨૩૪૫૬૭૮૯"   # Gujarati
    "੦੧੨੩੪੫੬੭੮੯"   # Gurmukhi (Punjabi)
    "٠١٢٣٤٥٦٧٨٩"   # Standard Arabic-Indic
    "۰۱۲۳۴۵۶۷۸۹",  # Extended Perso-Arabic / Urdu
    "0123456789" * 10,
)

# Verhoeff tables for 12-digit Indian Aadhaar checksum verification
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_validate(number_str: str) -> bool:
    """Validates a 12-digit Aadhaar string using the Verhoeff algorithm."""
    digits = re.sub(r"\D", "", number_str.translate(INDIC_AND_ARABIC_DIGIT_MAP))
    if len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def luhn_validate(number_str: str) -> bool:
    """Validates 13-19 digit payment card numbers using the Luhn checksum."""
    digits = re.sub(r"\D", "", number_str.translate(INDIC_AND_ARABIC_DIGIT_MAP))
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def normalize_indic_numerals(text: str) -> Tuple[str, str]:
    """
    Normalizes Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati,
    Gurmukhi, and Arabic-Indic/Urdu numerals to ASCII digits (0-9).
    Returns: (normalized_text, script_detected)
    """
    if not text:
        return "", "latin"

    script = "latin"
    if any("\u0900" <= c <= "\u097F" and c not in ("\u0964", "\u0965") for c in text):
        script = "devanagari"
    elif any("\u0980" <= c <= "\u09FF" for c in text):
        script = "bengali"
    elif any("\u0B80" <= c <= "\u0BFF" for c in text):
        script = "tamil"
    elif any("\u0C00" <= c <= "\u0C7F" for c in text):
        script = "telugu"
    elif any("\u0600" <= c <= "\u06FF" or "\uFB50" <= c <= "\uFEFF" for c in text):
        script = "urdu"

    return text.translate(INDIC_AND_ARABIC_DIGIT_MAP), script


def normalize_date_value(raw_val: str) -> Optional[str]:
    """Normalizes common Indian/European date formats (including handwritten OCR digit confusables) into ISO YYYY-MM-DD."""
    if not raw_val:
        return None
    norm, _ = normalize_indic_numerals(raw_val)
    clean = norm.strip()
    # Recover common handwritten digit confusables in numeric date strings (e.g. '26-1L2O26' -> '26-11-2026')
    clean = re.sub(r"(?<=\d)[LlIi|](?=\d)", "1-", clean)
    clean = re.sub(r"(?<=\d)[Oo](?=\d)", "0", clean)
    clean = re.sub(r"(?<=\d)[Ss](?=\d)", "5", clean)

    # YYYY-MM-DD
    m = re.search(r"\b(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})\b", clean)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    # DD/MM/YYYY or DD-MM-YYYY or DD/MM/YY or DD-MMYYYY
    m = re.search(r"\b(\d{1,2})[-/\.\s](\d{1,2})[-/\.\s]?(\d{2,4})\b", clean)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def is_plausible_date(iso_date: str, max_year: Optional[int] = None) -> bool:
    """Checks that an ISO YYYY-MM-DD date has a plausible calendar year (1900 <= year <= current_year + 1)."""
    if not iso_date:
        return False
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", str(iso_date).strip())
    if not m:
        return False
    yr = int(m.group(1))
    upper = max_year if max_year is not None else (datetime.date.today().year + 1)
    return 1900 <= yr <= upper


def normalize_amount_value(raw_val: str) -> Optional[float]:
    """Normalizes currency/Lakh/Crore formatted numbers like '₹ 1,37,340.00/-' or 'ரூ. 1,20,000/' -> float; rejects alphanumeric OCR noise."""
    if not raw_val:
        return None
    norm, _ = normalize_indic_numerals(raw_val)
    cleaned = re.sub(
        r"(?:Rs\.?|INR|USD|EUR|रुपये|रु\.?|ரூ\.?|रू\.?|টাকা|₹|\$|€|/-|/)",
        "",
        norm,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.replace(",", "").strip(" \t\u200c\u200d")
    if not cleaned or re.search(r"[A-Za-z\u0900-\u0DFF\u0600-\u06FF]", cleaned):
        return None
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def validate_field(field_name: str, value: str) -> Tuple[bool, Any, str]:
    """
    Validates and normalizes extracted field strings across Indic & Global scripts.
    Returns: `(is_valid, normalized_value, script_detected)`
    """
    if not value:
        return False, None, "latin"

    norm_text, script = normalize_indic_numerals(value)
    val_clean = norm_text.strip()
    fname = field_name.lower()

    if any(k in fname for k in ("amount", "total", "taxable", "cgst", "sgst", "igst", "balance", "income", "freight", "payable", "pay", "assessment")):
        if "words" in fname:
            return len(val_clean) > 2, val_clean, script
        amt = normalize_amount_value(val_clean)
        return (amt is not None), amt, script

    if "date" in fname or fname in ("dob", "ack_date", "visit_date"):
        iso_dt = normalize_date_value(val_clean)
        plausible = bool(iso_dt is not None and is_plausible_date(iso_dt))
        return plausible, iso_dt, script

    if "gstin" in fname:
        m = re.search(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9])\b", val_clean.upper())
        return (m is not None), (m.group(1) if m else None), script

    if fname == "pan":
        m = re.search(r"\b([A-Z]{5}\d{4}[A-Z])\b", val_clean.upper())
        return (m is not None), (m.group(1) if m else None), script

    if fname == "ifsc":
        m = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", val_clean.upper())
        return (m is not None), (m.group(1) if m else None), script

    if "phone" in fname or "mobile" in fname:
        digits = re.sub(r"\D", "", val_clean)
        if len(digits) >= 10:
            return True, digits[-10:], script
        return False, None, script

    if fname == "tax_id":
        clean_digits = re.sub(r"\D", "", val_clean)
        if len(clean_digits) == 9:
            return True, f"{clean_digits[:2]}-{clean_digits[2:]}", script
        if re.match(r"^\d{2}-\d{7}$", val_clean):
            return True, val_clean, script
        return False, None, script

    if fname == "micr_code" or fname == "micr":
        digits = re.sub(r"\D", "", val_clean)
        return (len(digits) >= 8), (digits if len(digits) >= 8 else None), script

    if fname == "account_or_id_number" or "account_no" in fname:
        m = re.search(r"([A-Z0-9X\-]{5,24})", val_clean, re.IGNORECASE)
        return (m is not None), (m.group(1).upper() if m else None), script

    return len(val_clean) > 0, val_clean, script
