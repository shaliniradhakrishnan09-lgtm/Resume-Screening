# train_resume_jd_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import re

# -------------------------
# 1. Load Data
# -------------------------
df = pd.read_csv("training_dataset.csv")  # CSV with resume_text, jd_text, label
df = df.dropna(subset=['label'])


df = pd.read_csv("training_dataset.csv", quotechar='"')  # ensure quotes handled
print(df[df['label'].isna()])  # shows rows with missing labels


# -------------------------
# 2. Text Cleaning
# -------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\S+@\S+", "", text)  # remove emails
    text = re.sub(r"\b\d{10}\b", "", text)  # remove 10-digit numbers
    text = re.sub(r"https?://\S+|www\.\S+", "", text)  # remove urls
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)  # remove special chars
    text = re.sub(r"\s+", " ", text)  # normalize spaces
    return text.strip()

df['resume_text'] = df['resume_text'].apply(clean_text)
df['jd_text'] = df['jd_text'].apply(clean_text)

# -------------------------
# 3. Generate Embeddings
# -------------------------
print("Loading SBERT model...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

resume_embeddings = sbert_model.encode(df['resume_text'].tolist())
jd_embeddings = sbert_model.encode(df['jd_text'].tolist())

# -------------------------
# 4. Feature Engineering
# -------------------------
# Option 1: Use cosine similarity only
cos_sim = [cosine_similarity([r], [j])[0][0] for r, j in zip(resume_embeddings, jd_embeddings)]
X = np.array(cos_sim).reshape(-1, 1)

# Option 2 (better): Concatenate embeddings
# X = np.hstack([resume_embeddings, jd_embeddings])

y = df['label'].values

# -------------------------
# 5. Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -------------------------
# 6. Model Training
# -------------------------
clf = Pipeline([
    ('scaler', StandardScaler()),  # normalize features
    ('lr', LogisticRegression())
])

clf.fit(X_train, y_train)

# -------------------------
# 7. Evaluation
# -------------------------
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------
# 8. Save Model
# -------------------------
joblib.dump(clf, "resume_jd_model.pkl")
print("Model saved as resume_jd_model.pkl")

