# llm_parser.py
import json
import re
from typing import Dict, Optional, Any, List

from openai import AzureOpenAI
from schemas import TenthResult, AadhaarDetails  # existing schemas
import fitz  # PyMuPDF, for vision branch
import base64
from io import BytesIO

# ===================== Regex Fallbacks =====================
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\d{10})")

def simple_fallback(texts_merged: str) -> Dict[str, Optional[str]]:
    email = None
    phone = None
    m_email = EMAIL_RE.search(texts_merged)
    if m_email:
        email = m_email.group(0)
    m_phone = PHONE_RE.search(texts_merged.replace(" ", ""))
    if m_phone:
        phone = m_phone.group(0)[-10:]
    return {"email": email, "phoneNumber": phone}

# ===================== TEXT MODE (your old logic) =====================

def build_llm_prompt(doc_chunks: Dict[str, str]) -> list:
    schema = {
        "metadata": {
            "candidateName": "string or null",
            "city": "string or null",
            "localAddress": "string or null",
            "permanentAddress": "string or null",
            "phoneNumber": "string or null",
            "email": "string or null",
            "employer": "string or null",
            "previousHrEmail": "string or null"
        },
        "documents": {
            "tenthResult": TenthResult.model_json_schema(),
            "aadhaarDetails": AadhaarDetails.model_json_schema(),
        }
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert data extraction AI. Your task is to analyze text from various "
                "candidate documents and populate a JSON object based on the provided schema. "
                "Rules:\n"
                "1. Return ONLY a single, valid JSON object. No explanations, no markdown.\n"
                "2. If a value isn't found, use `null` for that field. Do not invent data.\n"
                "3. For `aadhaarNumber`, remove spaces. For `dateOfBirth`, use YYYY-MM-DD format if possible.\n"
                "4. For `tenthResult`, calculate `percentage` if marks are available. If only CGPA is present, use that.\n"
                "5. Identify the educational board (e.g., CBSE, ICSE) if mentioned."
            ),
        },
        {
            "role": "user",
            "content": f"Extract information into this JSON schema:\n{json.dumps(schema, indent=2)}",
        },
    ]

    labeled_blobs = [f"=== START {key} ===\n{text}\n=== END {key} ===" for key, text in doc_chunks.items()]
    messages.append({
        "role": "user",
        "content": "Here are the document texts:\n\n" + "\n\n".join(labeled_blobs),
    })

    return messages

def parse_documents_with_llm(client: AzureOpenAI, deployment_name: str, doc_texts: Dict[str, str]) -> Dict[str, Any]:
    messages = build_llm_prompt(doc_texts)
    try:
        completion = client.chat.completions.create(
            model=deployment_name,
            temperature=0,
            max_tokens=2000,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content.strip()
        parsed_data = json.loads(content)
        return parsed_data
    except Exception as e:
        print(f"LLM parsing failed: {e}. Using simple fallback.")
        merged_text = "\n".join(doc_texts.values())
        fb = simple_fallback(merged_text)
        return {
            "metadata": {
                "candidateName": None, "city": None, "localAddress": None,
                "permanentAddress": None, "phoneNumber": fb.get("phoneNumber"),
                "email": fb.get("email"), "employer": None, "previousHrEmail": None
            },
            "documents": {
                "tenthResult": None,
                "aadhaarDetails": None,
            },
        }

# ===================== VISION MODE (new) =====================

# backend-maintained descriptions per doc type
DOC_DESCRIPTIONS: Dict[str, str] = {
    "tenthMarksheet": "This is a 10th / SSC / CBSE / ICSE marksheet. Extract student full name, father's name if present, roll/admission number, board name, exam year, list of subjects with marks, total, percentage/CGPA.",
    "twelfthMarksheet": "This is a 12th / HSC marksheet. Extract student name, roll number, board, year, stream if visible, subjects with marks, total, percentage.",
    "aadhaarOrDomicile": "This is an Indian ID / Aadhaar / domicile document. Extract name, date of birth, gender, address if visible, Aadhaar number without spaces.",
    "bachelorsDegree": "This is a degree / provisional certificate. Extract candidate name, university name, programme, department, date of issue, registration/enrollment number, class/division.",
    "resume": "This is a resume. Extract candidate name, email, phone number, current employer/org, total experience (if stated), top skills.",
    "salarySlips": "This is a salary / payslip. Extract employee name, employer/org, employee code/id, month/year, gross, total deductions, net pay.",
    "relievingLetter": "This is a relieving/experience letter. Extract employee name, employer, position, joining date, relieving date and the salary details make sure its in month or year format.",
}

def _pdf_bytes_to_images_b64(pdf_bytes: bytes, zoom: float = 2.0) -> List[str]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images_b64 = []
    # Limit to first 5 pages to avoid excessive tokens/latency
    for i in range(min(len(doc), 5)):
        page = doc.load_page(i)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        images_b64.append(base64.b64encode(img_bytes).decode("utf-8"))
    return images_b64

def parse_single_doc_with_vision(
    client: AzureOpenAI,
    deployment_name: str,
    file_bytes: bytes,
    filename: str,
    doc_key: str,
    description_override: Optional[str] = None,
) -> Dict[str, Any]:
    # 1. turn PDF/image → list of base64 PNGs
    images_b64 = []
    if filename.lower().endswith(".pdf"):
        images_b64 = _pdf_bytes_to_images_b64(file_bytes)
    else:
        # assume image
        images_b64 = [base64.b64encode(file_bytes).decode("utf-8")]

    # 2. pick description
    description = description_override or DOC_DESCRIPTIONS.get(
        doc_key,
        f"This is a document of type '{doc_key}'. Extract all useful fields and identifiers mentioned.",
    )

    # 3. build prompt
    prompt = f"""
You are an expert document parser.

Document type: {doc_key}
Description: {description}

Return ONLY JSON. If a field is missing, return it as null.

Verify if the provided image/PDF matches the description of '{doc_key}'.
- Set "is_valid_type" to true if it matches, false otherwise.
- Provide a "validation_reason" explaining your decision.

Suggested top-level shape:
{{
  "doc_type": "{doc_key}",
  "is_valid_type": true,
  "validation_reason": "Document is clearly a 10th marksheet...",
  "extracted": {{}}
}}
"""

    # Construct message content with text prompt + all images
    content_parts = [{"type": "text", "text": prompt}]
    for img_b64 in images_b64:
        content_parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img_b64}",
            },
        })

    resp = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {"role": "system", "content": "You extract structured data from images and PDFs."},
            {
                "role": "user",
                "content": content_parts,
            },
        ],
        temperature=0,
    )

    content = resp.choices[0].message.content.strip()
    # sometimes model adds ```json
    if content.startswith("```"):
        content = content.strip("`")
        content = content.split("\n", 1)[-1]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"doc_type": doc_key, "raw": content}

def compare_verification_details(
    client: AzureOpenAI,
    deployment_name: str,
    relieving_data: Dict[str, Any],
    verification_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compares details from the Relieving Letter (parsed via Vision) with 
    details received from the Previous HR verification email.
    """
    
    prompt = f"""
You are an expert HR verification analyst. Compare the following two datasets:

1. RELIEVING LETTER DATA (from candidate's document):
{json.dumps(relieving_data, indent=2)}

2. VERIFICATION EMAIL DATA (reply from previous employer):
{json.dumps(verification_data, indent=2)}

Task:
Compare the "Designation" and "Salary/CTC" and "Employment Period" if available.
- Handle format differences (e.g. "6 LPA" vs "600000", "Software Engineer" vs "SDE-1").
- Be lenient with minor formatting differences but strict about numbers.

Return ONLY a JSON object with this structure:
{{
  "match_status": "MATCH" | "MISMATCH" | "PARTIAL_MATCH",
  "reasoning": "Brief explanation of the comparison results.",
  "discrepancies": [
    {{
      "field": "Field Name (e.g. Salary)",
      "relieving_value": "Value from letter",
      "verification_value": "Value from email",
      "status": "MATCH" | "MISMATCH"
    }}
  ]
}}
"""

    try:
        resp = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that compares employment data."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content.strip()
        return json.loads(content)
    except Exception as e:
        print(f"Comparison failed: {e}")
        return {
            "match_status": "ERROR",
            "reasoning": f"LLM comparison failed: {str(e)}",
            "discrepancies": []
        }

def parse_email_reply(
    client: AzureOpenAI,
    deployment_name: str,
    email_body: str
) -> Dict[str, Any]:
    """
    Parses an email reply using LLM to extract verification details.
    """
    prompt = f"""
You are an expert data extractor. Extract the following details from the email reply below.
The email is a reply to an employment verification request.

Email Body:
\"\"\"
{email_body}
\"\"\"

Extract:
- "employmentPeriod": The duration or dates of employment mentioned.
- "designation": The job title or position confirmed.
- "lastDrawnCtc": The salary or CTC mentioned.
- "conductIssues": Any mention of performance or conduct issues.

Return ONLY a JSON object with these keys. If a field is not found, set it to null.
Example:
{{
  "employmentPeriod": "2 years",
  "designation": "Software Engineer",
  "lastDrawnCtc": "6 LPA",
  "conductIssues": "None"
}}
"""
    try:
        resp = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You extract structured data from emails."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content.strip()
        return json.loads(content)
    except Exception as e:
        print(f"Email parsing failed: {e}")
        return {}

def check_document_consistency(
    client: AzureOpenAI,
    deployment_name: str,
    all_extracted_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Checks for consistency of Name and Company Name across all parsed documents.
    """
    prompt = f"""
You are a strict compliance officer. Check the consistency of "Candidate Name" and "Company Name" across the following documents.

Extracted Data:
{json.dumps(all_extracted_data, indent=2)}

Task:
1. Identify the "Candidate Name" from all documents (e.g. 10th, 12th, Aadhaar, Relieving Letter, Salary Slip).
2. Identify the "Company Name" from employment documents (Relieving Letter, Salary Slip).
3. Check if the Candidate Name is consistent across ALL documents (allow minor spelling/format differences like "Kumar" vs "Kr").
4. Check if the Company Name matches between Relieving Letter and Salary Slips.

Return ONLY a JSON object:
{{
  "status": "CONSISTENT" | "INCONSISTENT",
  "summary": "Brief summary of findings",
  "inconsistencies": [
    {{
      "field": "Candidate Name" | "Company Name",
      "source_doc_1": "doc_type_a",
      "value_1": "Value A",
      "source_doc_2": "doc_type_b",
      "value_2": "Value B",
      "issue": "Explanation of mismatch"
    }}
  ]
}}
"""
    try:
        resp = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You check data consistency across documents."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content.strip()
        return json.loads(content)
    except Exception as e:
        print(f"Consistency check failed: {e}")
        return {
            "status": "ERROR",
            "summary": f"Check failed: {str(e)}",
            "inconsistencies": []
        }
