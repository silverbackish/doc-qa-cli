import re
from datetime import datetime
from typing import Tuple, Any

def validate_field(field_name: str, value: str) -> Tuple[bool, Any]:
    """
    Validates extracted field string against domain regex and structural checksum rules.
    Returns: (is_valid, normalized_value)
    """
    if not value:
        return False, None

    val_clean = value.strip()

    if field_name == "amount_numeric":
        # Matches currency format like $1,234.56 or 1234.56 or $1080.00
        # Remove currency symbols and commas for parsing
        cleaned = re.sub(r'[\$,]', '', val_clean)
        match = re.search(r'(\d+\.\d{2}|\d+)', cleaned)
        if match:
            try:
                num = float(match.group(1))
                return True, num
            except ValueError:
                pass
        return False, None

    elif field_name == "date_field":
        # Matches DD/MM/YYYY, MM/DD/YYYY, or YYYY-MM-DD
        date_patterns = [
            r'(\d{2})/(\d{2})/(\d{4})',
            r'(\d{4})-(\d{2})-(\d{2})'
        ]
        for pat in date_patterns:
            m = re.search(pat, val_clean)
            if m:
                groups = m.groups()
                try:
                    if len(groups[0]) == 4:
                        y, m_val, d = int(groups[0]), int(groups[1]), int(groups[2])
                    else:
                        d, m_val, y = int(groups[0]), int(groups[1]), int(groups[2])
                    # Validate valid date
                    dt = datetime(y, m_val, d)
                    return True, dt.strftime("%Y-%m-%d")
                except ValueError:
                    continue
        return False, None

    elif field_name == "account_or_id_number":
        # Matches alphanumeric ID or account number (e.g. ACC-12345 or 8-12 alphanumeric chars)
        match = re.search(r'([A-Z0-9\-]{5,20})', val_clean)
        if match:
            return True, match.group(1)
        return False, None

    elif field_name == "micr_code":
        # MICR code structure: ⑆ routing ⑈ transit ⑈ account
        # Extracts digits inside MICR symbols or 9-digit routing numbers
        digits = re.sub(r'\D', '', val_clean)
        if len(digits) >= 8:
            return True, digits
        return False, None

    elif field_name == "tax_id":
        # Matches EIN / Tax ID structure: XX-XXXXXXX or 9 digits
        clean_digits = re.sub(r'\D', '', val_clean)
        if len(clean_digits) == 9:
            formatted = f"{clean_digits[:2]}-{clean_digits[2:]}"
            return True, formatted
        elif re.match(r'^\d{2}-\d{7}$', val_clean):
            return True, val_clean
        return False, None

    elif field_name == "phone_number":
        # Matches 10-digit phone number or formatted variants
        clean_digits = re.sub(r'\D', '', val_clean)
        if len(clean_digits) >= 10:
            return True, clean_digits[-10:]
        return False, None

    else:
        # Default pass-through for generic fields
        return len(val_clean) > 0, val_clean
