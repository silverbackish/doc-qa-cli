import re
from typing import Dict, List, Any, Tuple

# ============================================================================
# Canonical Karmyug Document Taxonomy (F01 - F24)
# Supports Indic (hi, mr, bn, ta, te, ur, gu, kn, ml, pa) + Global (en, es, fr)
# ============================================================================

DOC_TYPE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "identity_kyc_card": {
        "family": "F01 Identity and civil registration cards",
        "unit": "U3",
        "fields": ["id_type", "id_number", "full_name", "father_name", "dob", "gender", "address"],
        "aliases": ["id_card", "aadhaar", "pan_card", "passport", "voter_id", "dni", "carte_identite"],
        "keywords": [
            "unique identification", "aadhaar", "income tax department", "permanent account number",
            "election commission", "passport", "date of birth", "आधार", "पहचान पत्र", "पैन",
            "ಗುರುತಿನ", "அடையாள அட்டை", "గుర్తింపు కార్డు", "documento nacional de identidad", "carte nationale",
        ],
    },
    "account_opening_form": {
        "family": "F02 Account opening and KYC forms",
        "unit": "U3",
        "fields": [
            "applicant_name", "name_hindi", "father_name", "dob", "gender.male", "gender.female",
            "gender.other", "pan", "aadhaar", "mobile", "email", "address", "account_type.savings",
            "account_type.current", "nominee_name", "nominee_relation", "place", "application_date",
        ],
        "aliases": ["kyc_form", "account_form", "bank_form", "application_form", "formulario_cuenta", "ouverture_compte"],
        "keywords": [
            "account opening form", "know your customer", "kyc", "nominee", "savings", "applicant",
            "खाता खोलने का फॉर्म", "खाते का प्रकार", "नामांकित व्यक्ति", "ग्राहक के हस्ताक्षर",
            "ख़ाता", "apertura de cuenta", "ouverture de compte", "titulaire",
        ],
    },
    "bank_statement": {
        "family": "F03 Bank statements and passbooks",
        "unit": "U3",
        "fields": [
            "bank_name", "branch", "ifsc", "account_no", "account_holder", "statement_period",
            "opening_balance", "closing_balance", "total_debit", "total_credit",
        ],
        "aliases": ["bank_statement", "bank statements", "passbook", "account_statement", "estado_cuenta", "releve_bancaire"],
        "keywords": [
            "statement of account", "account statement", "opening balance", "closing balance",
            "withdrawal", "deposit", "narration", "cheque/ref", "ifsc", "passbook", "बैंक विवरण",
            "पासबुक", "जमा", "निकासी", "வங்கி அறிக்கை", "బ్యాంక్ స్టేట్మెంట్",
            "estado de cuenta", "saldo inicial", "saldo final", "relevé de compte", "solde",
        ],
    },
    "bank_cheque": {
        "family": "F04 Negotiable instruments and cheques",
        "unit": "U3",
        "fields": ["payee_name", "amount_words", "amount_numeric", "cheque_date", "account_no", "ifsc", "cheque_no", "micr"],
        "aliases": ["cheque", "check", "cancelled_cheque", "cheque_bancario", "cheque_bancaire"],
        "keywords": [
            "or bearer", "rupees", "valid for three months", "pay ", "a/c payee", "micr",
            "अदा करें", "रुपये", "चेक", "காசோலை", "చెక్కు", "páguese a", "payez contre ce chèque",
        ],
    },
    "tax_return_filing": {
        "family": "F05 Tax filings and statutory certificates",
        "unit": "U3",
        "fields": ["pan", "assessment_year", "taxpayer_name", "gross_total_income", "total_tax_paid", "ack_no"],
        "aliases": ["itr", "form_16", "tax_return", "declaracion_impuestos", "avis_imposition"],
        "keywords": [
            "indian income tax return", "assessment year", "form no. 16", "tds", "gross total income",
            "आयकर रिटर्न", "निर्धारण वर्ष", "declaración de impuestos", "avis d'imposition",
        ],
    },
    "salary_payslip": {
        "family": "F06 Payroll and employment records",
        "unit": "U3",
        "fields": ["employee_name", "employee_id", "designation", "pay_period", "gross_earnings", "total_deductions", "net_pay", "uan"],
        "aliases": ["payslip", "salary_slip", "nomina", "bulletin_paie"],
        "keywords": [
            "payslip", "salary slip", "basic pay", "hra", "provident fund", "net pay", "earnings",
            "वेतन पर्ची", "मूल वेतन", "recibo de nómina", "bulletin de paie", "salaire net",
        ],
    },
    "gst_tax_invoice": {
        "family": "F07 Invoices, bills and receipts",
        "unit": "U3",
        "fields": [
            "supplier_name", "supplier_address", "supplier_gstin", "irn", "ack_no", "ack_date",
            "buyer_name", "buyer_gstin", "invoice_no", "invoice_date", "place_of_supply",
            "eway_bill_no", "total_taxable", "total_cgst", "total_sgst", "grand_total",
            "amount_words", "amount_in_words", "items",
            "items[0].description", "items[0].hsn", "items[0].qty", "items[0].rate",
            "items[0].taxable_value", "items[0].cgst_amount", "items[0].sgst_amount",
        ],
        "aliases": ["invoice", "tax_invoice", "gst_invoice", "bill", "factura", "facture"],
        "keywords": [
            "tax invoice", "gstin", "hsn", "cgst", "sgst", "igst", "taxable value", "invoice total",
            "invoice no", "irn:", "place of supply", "कर बीजक", "जीएसटीआईएन", "விலைப்பட்டியல்",
            "పన్ను ఇన్వాయిస్", "factura", "iva", "subtotal", "facture", "tva", "montant ttc",
        ],
    },
    "retail_receipt": {
        "family": "F07 Invoices, bills and receipts",
        "unit": "U3",
        "fields": ["merchant_name", "receipt_no", "receipt_date", "payment_mode", "subtotal", "tax_amount", "grand_total"],
        "aliases": ["receipt", "receipts", "receit", "receits", "cash_memo", "thermal_receipt", "recibo", "ticket_caisse", "reçu"],
        "keywords": [
            "cash memo", "retail invoice", "receipt", "thank you for shopping", "cashier", "pos",
            "change due", "रसीद", "नकद मेमो", "ரசீது", "రసీదు", "رسید", "recibo", "ticket de caisse", "reçu",
        ],
    },
    "utility_bill": {
        "family": "F08 Utility and telecom bills",
        "unit": "U3",
        "fields": ["provider_name", "consumer_no", "consumer_name", "bill_date", "due_date", "units_consumed", "bill_amount"],
        "aliases": ["electricity_bill", "water_bill", "gas_bill", "broadband_bill", "factura_luz", "facture_edf"],
        "keywords": [
            "electricity bill", "consumer number", "due date", "meter reading", "kwh", "tariff",
            "बिजली बिल", "उपभोक्ता क्रमांक", "மின் கட்டண", "కరెంటు బిల్లు", "factura de electricidad", "facture d'électricité",
        ],
    },
    "consignment_note": {
        "family": "F10 Trade and logistics documents",
        "unit": "U3",
        "fields": [
            "transporter_name", "transporter", "lr_no", "lr_date", "from_location", "to_location",
            "from", "to", "consignor", "consignee", "vehicle_no", "eway_bill_no", "packages",
            "description", "actual_weight_kg", "charged_weight_kg", "weight_kg",
            "freight", "freight_amount", "freight_terms.paid", "freight_terms.to_pay", "freight_terms.tbb",
        ],
        "aliases": ["lorry_receipt", "bilty", "waybill", "delivery_challan", "transport_receipt", "carta_porte", "bon_livraison"],
        "keywords": [
            "consignment note", "l.r. no", "lorry receipt", "consignor", "consignee", "e-way bill",
            "freight", "owner's risk", "roadways", "बिल्टी", "परिवहन", "सुपुर्दगी", "லாரி ரசீது",
            "లారీ రసీదు", "carta de porte", "bon de livraison", "bordereau d'expédition",
        ],
    },
    "hospital_final_bill": {
        "family": "F13 Health claim documents",
        "unit": "U3",
        "fields": [
            "hospital_name", "patient_name", "uhid", "ipd_no", "bill_no", "admission_date",
            "discharge_date", "doctor_name", "diagnosis", "gross_amount", "discount", "net_payable",
        ],
        "aliases": ["hospital_bill", "medical_bill", "discharge_bill", "health_claim", "factura_hospital", "facture_hopital"],
        "keywords": [
            "hospital", "final bill", "inpatient", "ipd", "uhid", "admission", "discharge",
            "room rent", "pharmacy", "pathology", "अस्पताल", "रोगी का नाम", "மருத்துவமனை",
            "ఆసుపత్రి బిల్లు", "हॉस्पिटल", "factura hospitalaria", "facture d'hôpital",
        ],
    },
    "prescription": {
        "family": "F14 Clinical records",
        "unit": "U3",
        "fields": [
            "doctor_name", "registration_no", "reg_no", "clinic_name", "patient_name",
            "patient_age", "age", "patient_sex", "sex", "visit_date", "date", "medications",
            "meds", "meds[0].name", "meds[0].frequency", "meds[0].duration", "advice",
        ],
        "aliases": ["prescription", "rx", "doctor_note", "clinical_note", "receta_medica", "ordonnance"],
        "keywords": [
            "mbbs", "rx", "tab.", "cap.", "syp.", "sos", "before food", "after food", "clinic",
            "patient", "चिकित्सक", "दवा", "மருத்துவர்", "डॉ.", "نسخہ", "receta médica", "ordonnance",
        ],
    },
    "record_of_rights_7_12": {
        "family": "F16 Land records and registered property documents",
        "unit": "U3",
        "fields": [
            "village", "taluka", "district", "survey_no", "tenure", "owners",
            "area_cultivable", "area_uncultivable", "area_total", "assessment", "mutation_nos", "other_rights",
        ],
        "aliases": ["satbara", "7_12", "land_record", "khatauni", "khasra", "patta", "chitta", "ror"],
        "keywords": [
            "गाव नमुना सात", "अधिकार अभिलेख पत्रक", "भूमापन क्रमांक", "भोगवटादार", "तलाठी",
            "जिरायत", "पोटखराब", "खतौनी", "खसरा", "जमाबंदी", "பட்டா", "சிட்டா", "पट्टा", "پٹواری", "فرد",
        ],
    },
    "court_order": {
        "family": "F17 Court, police and legal records",
        "unit": "U3",
        "fields": [
            "court_name", "court", "case_no", "plaintiff", "defendant", "order_title",
            "acts_sections", "operative_order", "order_date", "judge_name", "judge", "place",
        ],
        "aliases": ["court_order", "legal_order", "judgment", "fir", "affidavit", "sentencia", "jugement"],
        "keywords": [
            "in the court of", "civil judge", "plaintiff", "defendant", "versus", "injunction",
            "civil suit no", "code of civil procedure", "certified copy", "न्यायालय", "वादी", "प्रतिवादी",
            "நீதிமன்றம்", "ನ್ಯಾಯಾಲಯ", "ನ್ಯಾಯಾಧೀಶರು", "عدالت", "مدعی", "tribunal", "juzgado", "demandeur", "défendeur",
        ],
    },
    "income_certificate": {
        "family": "F18 Civil certificates and welfare documents",
        "unit": "U3",
        "fields": [
            "certificate_no", "issue_date", "applicant_name", "name", "father_name", "parent_spouse_name",
            "address", "annual_income", "purpose", "issuing_authority",
        ],
        "aliases": ["income_certificate", "caste_certificate", "domicile_certificate", "birth_certificate", "certificado_ingresos"],
        "keywords": [
            "income certificate", "revenue department", "annual family income", "tahsildar",
            "certify that", "வருமானச் சான்றிதழ்", "சான்றிதழ் எண்", "வட்டாட்சியர்",
            "आय प्रमाण पत्र", "तहसीलदार", "उत्पन्नाचा दाखला", "ఆదాయ ధృవీకరణ పత్రం",
            "certificado de ingresos", "attestation de revenus",
        ],
    },
    "public_notice": {
        "family": "F19 Government publications and rolls",
        "unit": "U3",
        "fields": ["issuing_office", "notice_no", "reference_no", "notice_date", "date", "subject", "issuing_authority"],
        "aliases": ["government_notice", "govt_notice", "notice", "circular", "gazette", "notification", "aviso_oficial", "avis_public"],
        "keywords": [
            "public notice", "circular", "notification", "office of the", "registrar", "controller of examinations",
            "اطلاعِ عام", "اطلاع عام", "دفترِ بلدیہ", "کمشنر", "نمبر:", "تاریخ:",
            "सूचना", "परिपत्र", "विश्वविद्यालय", "क्रमांक:", "दिनांक:", "कुलसचिव", "परीक्षा नियंत्रक",
            "அறிவிப்பு", "ప్రకటన", "aviso público", "avis au public", "circulaire",
        ],
    },
    "answer_booklet_page": {
        "family": "F20 Exam answer scripts",
        "unit": "U2",
        "fields": ["subject", "roll_no", "page_no", "question_no", "marks_awarded"],
        "aliases": ["answer_script", "exam_sheet", "answer_booklet", "math_sheet", "hoja_examen", "copie_examen"],
        "keywords": [
            "answer booklet", "board examination", "roll no", "solve the", "equation",
            "उत्तर पुस्तिका", "अनुक्रमांक", "परीक्षा", "விடைத்தாள்", "జవాబు పత్రం",
            "examen", "copie d'examen",
        ],
    },
    "book_page": {
        "family": "F23 Books, textbooks and periodicals",
        "unit": "U1",
        "fields": [],
        "aliases": ["book", "textbook", "novel", "story", "magazine", "newspaper", "libro", "livre"],
        "keywords": [
            "অধ্যায়", "গ্রামের", "अध्याय", "chapter ", "कैपिटल", "পাঠ", "அத்தியாயம்", "అధ్యాయం",
            "capítulo", "chapitre",
        ],
    },
    "general_document": {
        "family": "F24 General correspondence and miscellaneous documents",
        "unit": "U3",
        "fields": ["title", "document_date", "reference_no", "sender", "recipient"],
        "aliases": ["misc", "other", "unknown", "document", "letter"],
        "keywords": [],
    },
}


# Unicode script ranges -> (ISO 15924 script, default ISO 639-1 language)
UNICODE_SCRIPT_RANGES: List[Tuple[str, str, str, str]] = [
    ("\u0900", "\u097F", "Deva", "hi"),   # Devanagari (disambiguated hi vs mr below)
    ("\u0980", "\u09FF", "Beng", "bn"),   # Bengali / Assamese
    ("\u0A00", "\u0A7F", "Gurm", "pa"),   # Gurmukhi (Punjabi)
    ("\u0A80", "\u0AFF", "Gujr", "gu"),   # Gujarati
    ("\u0B00", "\u0B7F", "Orya", "or"),   # Odia
    ("\u0B80", "\u0BFF", "Taml", "ta"),   # Tamil
    ("\u0C00", "\u0C7F", "Telu", "te"),   # Telugu
    ("\u0C80", "\u0CFF", "Knda", "kn"),   # Kannada
    ("\u0D00", "\u0D7F", "Mlym", "ml"),   # Malayalam
    ("\u0600", "\u06FF", "Arab", "ur"),   # Perso-Arabic / Urdu
    ("\u0750", "\u077F", "Arab", "ur"),   # Arabic Supplement
    ("\uFB50", "\uFDFF", "Arab", "ur"),   # Arabic Presentation Forms-A
    ("\uFE70", "\uFEFF", "Arab", "ur"),   # Arabic Presentation Forms-B
]

MARATHI_MARKERS = {
    "आहे", "आहेत", "गाव", "तालुका", "जिल्हा", "नमुना", "सात", "भोगवटादार", "तलाठी",
    "आणि", "यातील", "वरून", "केला", "पाहणी", "शेती", "महाराष्ट्र", "दाखला", "यांचा",
}

HINDI_MARKERS = {
    "है", "हैं", "में", "के", "की", "का", "को", "से", "द्वारा", "विश्वविद्यालय",
    "खाता", "पूरा", "पिता", "पति", "घोषणा", "दिनांक", "क्रमांक", "परीक्षा",
}

URDU_MARKERS = {
    "ہے", "ہیں", "کے", "کی", "کو", "میں", "سے", "تک", "اطلاع", "بلدیہ", "کمشنر", "عوام", "گے", "گی",
}

SPANISH_MARKERS = {
    "factura", "fecha", "importe", "impuesto", "dirección", "número", "cliente",
    "recibo", "cuenta", "banco", "total a pagar", "señor", "artículo", "cantidad",
}

FRENCH_MARKERS = {
    "facture", "montant", "adresse", "numéro", "relevé", "banque", "société",
    "ordonnance", "médecin", "attestation", "déclaration", "tva", "ttc", "client",
}


def detect_scripts_and_languages(text: str) -> Tuple[List[str], List[str]]:
    """
    Detects ISO 15924 scripts and ISO 639-1 languages from Unicode text,
    including Marathi vs Hindi (Deva), Urdu vs Arabic (Arab), and English vs Spanish vs French (Latn).
    """
    if not text or not text.strip():
        return ["Latn"], ["en"]

    script_counts: Dict[str, int] = {}
    latin_count = 0

    for ch in text:
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00C0" <= ch <= "\u024F"):
            latin_count += 1
            script_counts["Latn"] = script_counts.get("Latn", 0) + 1
            continue
        if ch in ("\u0964", "\u0965"):
            # Shared Indic Danda / Double Danda punctuation across Deva, Beng, etc.
            continue
        for lo, hi, sc_code, _ in UNICODE_SCRIPT_RANGES:
            if lo <= ch <= hi:
                script_counts[sc_code] = script_counts.get(sc_code, 0) + 1
                break

    if not script_counts:
        return ["Latn"], ["en"]

    total_alpha = max(1, sum(script_counts.values()))
    # Keep scripts representing at least 4% of alphabetic characters (or >= 5 chars)
    ordered_scripts = [
        sc for sc, cnt in sorted(script_counts.items(), key=lambda kv: kv[1], reverse=True)
        if cnt >= 5 or (cnt / total_alpha) >= 0.04
    ]
    if not ordered_scripts:
        ordered_scripts = [max(script_counts.items(), key=lambda kv: kv[1])[0]]

    tokens_lower = set(re.findall(r"[\w\u0900-\u0DFF\u0600-\u06FF]+", text.lower()))
    languages: List[str] = []

    for sc in ordered_scripts:
        if sc == "Deva":
            mr_hits = sum(1 for m in MARATHI_MARKERS if m in text)
            hi_hits = sum(1 for h in HINDI_MARKERS if h in text)
            # Check retroflex Marathi 'ळ' (\u0933) which is rare in standard Hindi
            if "ळ" in text:
                mr_hits += 2
            lang = "mr" if mr_hits > hi_hits else "hi"
            if lang not in languages:
                languages.append(lang)
        elif sc == "Arab":
            ur_hits = sum(1 for u in URDU_MARKERS if u in text)
            # Urdu specific letters: ٹ ڈ ڑ ں ے ہ پ چ گ
            if any(c in text for c in "ٹڈڑںےہپچگ"):
                ur_hits += 3
            lang = "ur" if ur_hits > 0 else "ar"
            if lang not in languages:
                languages.append(lang)
        elif sc == "Latn":
            es_hits = sum(1 for w in SPANISH_MARKERS if w in tokens_lower or w in text.lower())
            fr_hits = sum(1 for w in FRENCH_MARKERS if w in tokens_lower or w in text.lower())
            if any(c in text.lower() for c in "ñ¿¡"):
                es_hits += 2
            if any(c in text.lower() for c in "çœêèàù"):
                fr_hits += 2
            if es_hits >= 2 and es_hits > fr_hits:
                lang = "es"
            elif fr_hits >= 2 and fr_hits > es_hits:
                lang = "fr"
            else:
                lang = "en"
            if lang not in languages:
                languages.append(lang)
        else:
            default_map = {s: l for _, _, s, l in UNICODE_SCRIPT_RANGES}
            lang = default_map.get(sc, "en")
            if lang not in languages:
                languages.append(lang)

    return ordered_scripts, languages


def detect_line_script(line_text: str) -> str:
    scripts, _ = detect_scripts_and_languages(line_text)
    return scripts[0] if scripts else "Latn"
