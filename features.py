# features.py
import re
from sentence_transformers import SentenceTransformer, util

# ---------------------------
# 1. Load SBERT model
# ---------------------------
_sbert_model = None

def load_vectorizer(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None


def load_sbert_model(path="all-MiniLM-L6-v2"):
    """
    Loads a pretrained Sentence-BERT model (only once).
    """
    global _sbert_model
    if _sbert_model is None:
        print("[INFO] Loading SBERT model...")
        _sbert_model = SentenceTransformer(path)
    return _sbert_model


# ---------------------------
# 2. Text cleaning
# ---------------------------
def clean_text(text: str) -> str:
    """
    Lowercase, remove special characters, and extra spaces.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------------------------
# 3. Compute embedding similarity
# ---------------------------
def compute_embedding_similarity(embedder, text1, text2) -> float:
    """
    Compute cosine similarity between two texts using SBERT embeddings.
    """
    model = load_sbert_model()
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    similarity = util.cos_sim(emb1, emb2).item()
    return similarity
def generate_embeddings(jd_text, resume_text):
    """
    Generate SBERT embeddings for job description and resume text.
    Returns: (jd_emb, resume_emb)
    """
    model = load_sbert_model()
    jd_emb = model.encode(jd_text, convert_to_numpy=True)
    resume_emb = model.encode(resume_text, convert_to_numpy=True)
    return jd_emb, resume_emb

