# bias_and_feedback.py
import re

def remove_sensitive_info(text):
    """
    Basic anonymization: remove emails, phone numbers, DOB-like patterns, pronouns.
    For production, use NER to remove names robustly (spaCy).
    """
    if not text:
        return text
    cleaned = text
    # emails
    cleaned = re.sub(r'\S+@\S+\.\S+', ' ', cleaned)
    # phone numbers (various formats)
    cleaned = re.sub(r'(\+?\d[\d\-\s]{7,}\d)', ' ', cleaned)
    # dates like dd/mm/yyyy or mm-yyyy
    cleaned = re.sub(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', ' ', cleaned)
    # ages
    cleaned = re.sub(r'\b\d{1,2}\s?(years old|yrs|yo)\b', ' ', cleaned, flags=re.IGNORECASE)
    # simple pronouns removal (not perfect)
    cleaned = re.sub(r'\b(he|she|his|her|mr|ms|mrs)\b', ' ', cleaned, flags=re.IGNORECASE)
    # remove extra spaces
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def extract_snippet(text, keywords, window=120):
    """
    Return a short snippet centered around the first matched keyword.
    """
    text_lower = text.lower()
    for kw in keywords:
        pos = text_lower.find(kw.lower())
        if pos != -1:
            start = max(0, pos - window//2)
            end = min(len(text), pos + window//2)
            return text[start:end].strip()
    # fallback: first 150 chars
    return (text[:150] + "...") if len(text) > 150 else text

def skill_gap_analysis(resume_text, jd_text, skills_list):
    """
    skills_list: canonical skill names (e.g. ["Python","SQL","Docker"])
    Compare using lowercase but return original-case lists for display.
    """
    r = resume_text.lower() if resume_text else ""
    jd = jd_text.lower() if jd_text else ""
    resume_skills = [s for s in skills_list if s.lower() in r]
    jd_skills = [s for s in skills_list if s.lower() in jd]
    matched = [s for s in resume_skills if s in jd_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    return matched, missing
