import os
import joblib
import re
import csv
from flask import Flask, render_template, request, redirect, session, send_file, send_from_directory, url_for
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from parser import extract_text_from_bytes, detect_language, clean_text_for_nlp
from bias_and_feedback import remove_sensitive_info, skill_gap_analysis
from utils import save_results_csv
import sqlite3

DB_NAME = "app.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_title TEXT,
            num_resumes INTEGER,
            best_candidate TEXT,
            fit_score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()


# ---------------------------- Flask setup ----------------------------
app = Flask(__name__)
app.secret_key = "your_secret_key"  # required for session
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------------------- Hardcoded credentials ----------------------------
USERNAME = "admin"
PASSWORD = "password123"

# ---------------------------- Load trained models ----------------------------
MODEL_PATH = "resume_jd_model.pkl"
EMBED_MODEL_PATH = "models/embedding_model"

clf = joblib.load(MODEL_PATH)
embedder = SentenceTransformer('all-MiniLM-L6-v2')
if os.path.exists(EMBED_MODEL_PATH):
    embedder = SentenceTransformer(EMBED_MODEL_PATH)

CANONICAL_SKILLS = [
    "Python","SQL","Machine Learning","Deep Learning","NLP",
    "Docker","Kubernetes","AWS","Azure","Tableau",
    "Java","C++","Excel","Photoshop","Illustrator","InDesign",
    "Canva","Figma","UI/UX","Typography","Power BI","Business Analysis"
]

# ---------------------------- Rule-based fallback ----------------------------
def rule_based_score(resume_text, jd_text):
    resume_l = resume_text.lower()
    jd_l = jd_text.lower()
    jd_skills = [s for s in CANONICAL_SKILLS if s.lower() in jd_l]
    matched = [s for s in CANONICAL_SKILLS if s.lower() in resume_l and s in jd_skills]
    keyword_pct = int(len(matched) / len(jd_skills) * 100) if jd_skills else 0
    exp_years = 0
    m = re.search(r'(\d+)\s+years', resume_l)
    if m:
        exp_years = int(m.group(1))
    exp_score = min(100, exp_years * 10)
    score = int(0.6 * keyword_pct + 0.4 * exp_score)
    return score, keyword_pct, exp_score, matched, jd_skills

# ---------------------------- Routes ----------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == USERNAME and password == PASSWORD:
            session["logged_in"] = True
            return redirect("/")  # back to home
        else:
            error = "Invalid username or password"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    return redirect("/")

@app.route("/screen", methods=["POST"])
def screen():
    jd_text = request.form.get("job_description", "").strip()
    if not jd_text:
        jd_file = request.files.get("jd_file")
        if not jd_file or not jd_file.filename:
            return "❌ Please provide a Job Description.", 400
        jd_bytes = jd_file.read()
        jd_text = extract_text_from_bytes(jd_file.filename, jd_bytes)

    uploaded = request.files.getlist("resumes")
    if not uploaded or all(f.filename == "" for f in uploaded):
        return render_template("results.html", candidates=[], job_title=jd_text, csv_path=None)

    candidates = []
    for file in uploaded:
        if not file or not file.filename:
            continue
        filename = file.filename
        file_bytes = file.read()
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.seek(0)
        file.save(save_path)

        raw_text = extract_text_from_bytes(filename, file_bytes)
        cleaned = clean_text_for_nlp(raw_text)
        anonymized = remove_sensitive_info(cleaned)

        try:
            r_emb = embedder.encode([anonymized])[0]
            j_emb = embedder.encode([jd_text])[0]
            sim = cosine_similarity([r_emb], [j_emb])[0][0]
            prob = clf.predict_proba([[sim]])[0][1] if hasattr(clf, "predict_proba") else 0.5
            score = round(prob * 100, 2)
        except Exception:
            score, _, _, _, _ = rule_based_score(anonymized, jd_text)

        matched_skills, missing_skills = skill_gap_analysis(anonymized, jd_text, CANONICAL_SKILLS)
        candidate = {
            "Resume": filename,
            "Fit Score": score,
            "Matched Skills": ", ".join(matched_skills) if matched_skills else "None",
            "Missing Skills": ", ".join(missing_skills) if missing_skills else "None",
        }
        candidates.append(candidate)

    candidates = sorted(candidates, key=lambda x: x["Fit Score"], reverse=True)
    csv_path = save_results_csv(candidates, outpath=os.path.join(app.config["UPLOAD_FOLDER"], "candidate_ranking.csv"))
    return render_template("results.html", candidates=candidates, job_title=jd_text, csv_path=csv_path)

@app.route("/dashboard")
def dashboard():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    csv_path = os.path.join(app.config["UPLOAD_FOLDER"], "candidate_ranking.csv")

    if not os.path.exists(csv_path):
        return render_template("results.html", candidates=[], job_title="No Results Yet", csv_path=None)
    
    candidates = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                row["Fit Score"] = float(row.get("Fit Score", 0))
            except ValueError:
                row["Fit Score"] = 0
            candidates.append(row)

    candidates = sorted(candidates, key=lambda x: x["Fit Score"], reverse=True)
    return render_template("results.html", candidates=candidates, job_title="Latest Screening Results", csv_path=csv_path)


@app.route("/download")
def download_results():
    path = os.path.join(app.config["UPLOAD_FOLDER"], "candidate_ranking.csv")
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    return "No results file", 404

@app.route("/preview/<filename>")
def preview_resume(filename):
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(path):
        return "Resume not found", 404
    with open(path, "rb") as f:
        raw_text = extract_text_from_bytes(filename, f.read())
    return f"<h2>Preview of {filename}</h2><pre>{raw_text}</pre>"

@app.route("/download_resume/<filename>")
def download_resume(filename):
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if os.path.exists(path):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=True)
    return "Resume not found", 404

# ---------------------------- Run Flask ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
