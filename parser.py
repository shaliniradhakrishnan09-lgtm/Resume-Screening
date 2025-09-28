# parsers.py
import docx
import pdfplumber
import os
import re
from langdetect import detect, LangDetectException

def extract_text_from_docx_path(path):
    try:
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs if p.text])
    except Exception as e:
        print("DOCX parse error:", e)
        return ""

def extract_text_from_pdf_path(path):
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += "\n" + page_text
        return text
    except Exception as e:
        print("PDF parse error:", e)
        return ""

def extract_text_from_txt_path(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print("TXT parse error:", e)
        return ""

def extract_text_from_bytes(filename, file_bytes):
    """
    When handling uploads from Flask (werkzeug FileStorage), we often get bytes.
    filename: original filename string
    file_bytes: bytes-like (file.read())
    For simplicity, this function writes a temp file and uses existing extractors.
    """
    import tempfile
    _, ext = os.path.splitext(filename.lower())
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        if ext == ".docx":
            return extract_text_from_docx_path(tmp_path)
        elif ext == ".pdf":
            return extract_text_from_pdf_path(tmp_path)
        elif ext == ".txt":
            return extract_text_from_txt_path(tmp_path)
        else:
            return ""
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

# Cleaning pipeline (keeps original for display separately)
def clean_text_for_nlp(text):
    text = text or ""
    # optional: keep original-case for display, use lowercase for processing
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML tags
    text = re.sub(r"[^0-9A-Za-z\s\.\-/,]", " ", text)  # keep punctuation dots, slashes if needed
    text = re.sub(r"\s+", " ", text).strip()
    return text

def to_lower(text):
    return text.lower() if text else text

def detect_language(text):
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"
