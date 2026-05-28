"""
Field Extraction Service — Extract structured data from specific document types.
Uses LLM-based extraction driven by the TF classifier result.
"""
from sqlalchemy.orm import Session
from backend.models.database import ExtractedField, DocumentChunk
from backend.services.llm_service import get_llm


# Field templates per document type
EXTRACTION_TEMPLATES = {
    "invoice": [
        "invoice_number", "invoice_date", "due_date",
        "vendor_name", "vendor_address", "customer_name",
        "subtotal", "tax_amount", "total_amount", "currency"
    ],
    "resume": [
        "full_name", "email", "phone_number", "location",
        "job_title", "years_of_experience", "education",
        "skills", "current_company"
    ],
    "form": [
        "form_title", "form_number", "date",
        "applicant_name", "organization"
    ],
    "report": [
        "title", "author", "date", "organization", "executive_summary"
    ]
}


def extract_fields(document_id: int, doc_type: str, db: Session) -> list[dict]:
    """
    Extract structured fields from a document based on its type.
    Uses the LLM to parse fields from the document text.
    """
    template = EXTRACTION_TEMPLATES.get(doc_type)
    if not template:
        return []

    llm = get_llm()

    # Get first few chunks of the document (fields are usually at the top)
    chunks = db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).order_by(DocumentChunk.chunk_index).limit(5).all()

    if not chunks:
        return []

    text = "\n".join([c.chunk_text for c in chunks])

    # Build extraction prompt
    fields_list = ", ".join(template)
    prompt = f"""Extract the following fields from this {doc_type} document. 
Return each field on a new line in the format: field_name: value
If a field is not found, write: field_name: NOT_FOUND

Fields to extract: {fields_list}

Document text:
{text[:3000]}

Extracted fields:"""

    response = llm.invoke(prompt).strip()

    # Parse response into structured fields
    extracted = []
    for line in response.split("\n"):
        line = line.strip()
        if ":" in line:
            parts = line.split(":", 1)
            field_name = parts[0].strip().lower().replace(" ", "_")
            field_value = parts[1].strip()

            if field_value and field_value != "NOT_FOUND":
                field_record = ExtractedField(
                    document_id=document_id,
                    field_name=field_name,
                    field_value=field_value,
                    confidence=0.8,  # LLM-based extraction confidence
                    page_number=1
                )
                db.add(field_record)
                extracted.append({
                    "field_name": field_name,
                    "field_value": field_value
                })

    db.commit()
    return extracted
