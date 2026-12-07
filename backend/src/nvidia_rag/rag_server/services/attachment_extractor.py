import io
import re
import base64
import logging
from typing import Dict, Any, List, Tuple, Optional

logger = logging.getLogger(__name__)

# Supported MIME types and extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".svg"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml", ".log", ".sql", ".py", ".js", ".ts", ".html"}


def _clean_base64_and_get_mime(raw_b64: str, default_mime: str = "application/octet-stream") -> Tuple[str, str]:
    """
    Strips data URL prefixes (e.g. data:image/png;base64,) if present and returns clean base64 + detected mime.
    """
    raw_b64 = raw_b64.strip()
    if raw_b64.startswith("data:"):
        match = re.match(r"^data:([^;]+);base64,(.+)$", raw_b64, re.DOTALL)
        if match:
            return match.group(2).strip(), match.group(1).strip()
    return raw_b64, default_mime


def _infer_file_type(filename: str, mime_type: Optional[str] = None, explicit_type: Optional[str] = None) -> str:
    """Infers high-level file type (pdf, word, image, text, document)."""
    if explicit_type and explicit_type.lower() in ["pdf", "word", "image", "text", "document"]:
        return explicit_type.lower()
    
    ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
    mime = (mime_type or "").lower()

    if ext == ".pdf" or "pdf" in mime:
        return "pdf"
    if ext in [".docx", ".doc"] or "word" in mime or "officedocument" in mime:
        return "word"
    if ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
        return "image"
    if ext in [".txt", ".csv", ".md", ".json", ".xml", ".yaml", ".yml", ".log", ".sql", ".py", ".js", ".ts", ".html"] or mime.startswith("text/"):
        return "text"
    
    return "document"


def _infer_image_mime_type(filename: str, mime_type: Optional[str] = None) -> str:
    """Determines proper image MIME type."""
    if mime_type and mime_type.startswith("image/"):
        return mime_type.lower()
    ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
    mapping = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".svg": "image/svg+xml"
    }
    return mapping.get(ext, "image/jpeg")


def extract_attachment_content(attachment: Any) -> Dict[str, Any]:
    """
    Extracts text, metadata, or multimodal payload from an attachment object or dict.
    Returns:
        Dict with keys: id, name, type, mime_type, size, text, data_url, base64, is_image, page_count, error
    """
    # Support dict or Pydantic model
    if hasattr(attachment, "model_dump"):
        att_dict = attachment.model_dump()
    elif hasattr(attachment, "dict"):
        att_dict = attachment.dict()
    elif isinstance(attachment, dict):
        att_dict = attachment
    else:
        att_dict = {
            "name": getattr(attachment, "name", "unknown_file"),
            "type": getattr(attachment, "type", None),
            "mime_type": getattr(attachment, "mime_type", None),
            "size": getattr(attachment, "size", 0),
            "data_url": getattr(attachment, "data_url", None),
            "base64": getattr(attachment, "base64", None),
            "text_content": getattr(attachment, "text_content", None),
            "id": getattr(attachment, "id", None),
        }

    att_id = att_dict.get("id") or ""
    filename = att_dict.get("name") or "unnamed_attachment"
    explicit_type = att_dict.get("type")
    mime_type = att_dict.get("mime_type")
    file_type = _infer_file_type(filename, mime_type, explicit_type)
    text_content = att_dict.get("text_content")
    raw_b64 = att_dict.get("base64")
    data_url = att_dict.get("data_url")

    # If data_url was provided and no base64, extract base64 from data_url
    if data_url and not raw_b64:
        clean_b64, extracted_mime = _clean_base64_and_get_mime(data_url, mime_type or "application/octet-stream")
        raw_b64 = clean_b64
        if not mime_type or mime_type == "application/octet-stream":
            mime_type = extracted_mime

    # If raw_b64 contains data URL prefix, strip it
    if raw_b64:
        clean_b64, extracted_mime = _clean_base64_and_get_mime(raw_b64, mime_type or "application/octet-stream")
        raw_b64 = clean_b64
        if not mime_type or mime_type == "application/octet-stream":
            mime_type = extracted_mime

    # 1. If text_content was already pre-extracted by client
    if text_content and text_content.strip():
        return {
            "id": att_id,
            "name": filename,
            "type": file_type,
            "mime_type": mime_type or "text/plain",
            "size": att_dict.get("size", len(text_content)),
            "text": text_content.strip(),
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": 1,
            "error": None
        }

    # 2. If it's an Image file -> Prepare for Multimodal Vision (GPT-4o / GPT-Vision)
    if file_type == "image":
        img_mime = _infer_image_mime_type(filename, mime_type)
        final_data_url = data_url
        if not final_data_url and raw_b64:
            final_data_url = f"data:{img_mime};base64,{raw_b64}"
        elif final_data_url and not final_data_url.startswith("data:"):
            final_data_url = f"data:{img_mime};base64,{final_data_url}"

        return {
            "id": att_id,
            "name": filename,
            "type": "image",
            "mime_type": img_mime,
            "size": att_dict.get("size", len(raw_b64 or "")),
            "text": f"[Attached Image: {filename}]",
            "data_url": final_data_url,
            "base64": raw_b64,
            "is_image": True,
            "page_count": 1,
            "error": None if raw_b64 or final_data_url else "No base64 image data provided"
        }

    # If no base64 content for document types, return empty
    if not raw_b64:
        return {
            "id": att_id,
            "name": filename,
            "type": file_type,
            "mime_type": mime_type or "application/octet-stream",
            "size": att_dict.get("size", 0),
            "text": "",
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": 0,
            "error": "No file content or base64 data provided"
        }

    try:
        file_bytes = base64.b64decode(raw_b64)
    except Exception as e:
        logger.error(f"Base64 decode error for {filename}: {e}")
        return {
            "id": att_id,
            "name": filename,
            "type": file_type,
            "mime_type": mime_type or "application/octet-stream",
            "size": att_dict.get("size", 0),
            "text": f"[Failed to decode base64 for file: {filename}]",
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": 0,
            "error": f"Base64 decode error: {e}"
        }

    # 3. PDF Extraction (PyMuPDF / fitz, with fallback to pdfplumber)
    if file_type == "pdf" or filename.lower().endswith(".pdf"):
        extracted_pages = []
        page_count = 0
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = len(doc)
            for i, page in enumerate(doc):
                p_text = page.get_text().strip()
                if p_text:
                    extracted_pages.append(f"--- [Page {i + 1}] ---\n{p_text}")
        except Exception as fitz_err:
            logger.warning(f"PyMuPDF failed for {filename}, attempting pdfplumber fallback: {fitz_err}")
            try:
                import pdfplumber
                with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                    page_count = len(pdf.pages)
                    for i, page in enumerate(pdf.pages):
                        p_text = (page.extract_text() or "").strip()
                        if p_text:
                            extracted_pages.append(f"--- [Page {i + 1}] ---\n{p_text}")
            except Exception as plumber_err:
                logger.error(f"pdfplumber also failed for {filename}: {plumber_err}")
                return {
                    "id": att_id,
                    "name": filename,
                    "type": "pdf",
                    "mime_type": "application/pdf",
                    "size": len(file_bytes),
                    "text": f"[Error extracting text from PDF '{filename}': {plumber_err}]",
                    "data_url": None,
                    "base64": None,
                    "is_image": False,
                    "page_count": page_count,
                    "error": str(plumber_err)
                }

        full_text = "\n\n".join(extracted_pages) if extracted_pages else "[Empty PDF document or scanned image-only PDF]"
        return {
            "id": att_id,
            "name": filename,
            "type": "pdf",
            "mime_type": "application/pdf",
            "size": len(file_bytes),
            "text": full_text,
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": page_count,
            "error": None
        }

    # 4. Word Document Extraction (.docx / .doc)
    if file_type == "word" or filename.lower().endswith((".docx", ".doc")):
        try:
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            parts = []
            
            # Paragraphs
            for p in doc.paragraphs:
                p_txt = p.text.strip()
                if p_txt:
                    parts.append(p_txt)
            
            # Tables
            for t_idx, table in enumerate(doc.tables, 1):
                table_rows = []
                for row in table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        table_rows.append(" | ".join(cells))
                if table_rows:
                    parts.append(f"\n[Table {t_idx}]\n" + "\n".join(table_rows))

            full_text = "\n\n".join(parts) if parts else "[Empty Word Document]"
            return {
                "id": att_id,
                "name": filename,
                "type": "word",
                "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "size": len(file_bytes),
                "text": full_text,
                "data_url": None,
                "base64": None,
                "is_image": False,
                "page_count": 1,
                "error": None
            }
        except Exception as docx_err:
            logger.error(f"Error parsing Word doc {filename}: {docx_err}")
            return {
                "id": att_id,
                "name": filename,
                "type": "word",
                "mime_type": "application/docx",
                "size": len(file_bytes),
                "text": f"[Error extracting Word document '{filename}': {docx_err}]",
                "data_url": None,
                "base64": None,
                "is_image": False,
                "page_count": 0,
                "error": str(docx_err)
            }

    # 5. Plaintext / Code / CSV / JSON / Markdown
    try:
        decoded_text = file_bytes.decode("utf-8", errors="replace").strip()
        return {
            "id": att_id,
            "name": filename,
            "type": "text",
            "mime_type": mime_type or "text/plain",
            "size": len(file_bytes),
            "text": decoded_text if decoded_text else "[Empty Text File]",
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": 1,
            "error": None
        }
    except Exception as txt_err:
        logger.error(f"Error decoding text for {filename}: {txt_err}")
        return {
            "id": att_id,
            "name": filename,
            "type": file_type,
            "mime_type": mime_type or "application/octet-stream",
            "size": len(file_bytes),
            "text": f"[Unreadable document content: {filename}]",
            "data_url": None,
            "base64": None,
            "is_image": False,
            "page_count": 0,
            "error": str(txt_err)
        }


def process_attachments(attachments: Optional[List[Any]]) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Processes a list of attachments into:
    1. attached_context (str): formatted text block of all document contents.
    2. image_attachments (List[Dict]): images with data_urls ready for GPT Multimodal Vision.
    3. attachments_summary (List[Dict]): metadata summary for audit logs & response.
    """
    if not attachments:
        return "", [], []

    extracted_docs = []
    image_attachments = []
    attachments_summary = []

    for att in attachments:
        parsed = extract_attachment_content(att)
        
        summary_item = {
            "id": parsed.get("id"),
            "name": parsed.get("name"),
            "type": parsed.get("type"),
            "mime_type": parsed.get("mime_type"),
            "size": parsed.get("size", 0),
            "page_count": parsed.get("page_count", 1),
            "is_image": parsed.get("is_image", False),
            "text_length": len(parsed.get("text", "")),
            "error": parsed.get("error")
        }
        attachments_summary.append(summary_item)

        if parsed.get("is_image"):
            if parsed.get("data_url"):
                image_attachments.append({
                    "id": parsed.get("id"),
                    "name": parsed.get("name"),
                    "mime_type": parsed.get("mime_type"),
                    "data_url": parsed.get("data_url"),
                    "text": parsed.get("text", "")
                })
        elif parsed.get("text"):
            extracted_docs.append(parsed)

    attached_context_blocks = []
    for doc in extracted_docs:
        header = f"=== ATTACHED USER DOCUMENT: {doc['name']} (TYPE: {str(doc.get('type', 'DOC')).upper()}) ==="
        footer = f"=== END ATTACHED DOCUMENT: {doc['name']} ==="
        attached_context_blocks.append(f"{header}\n{doc['text']}\n{footer}")

    attached_context = "\n\n".join(attached_context_blocks)
    return attached_context, image_attachments, attachments_summary
