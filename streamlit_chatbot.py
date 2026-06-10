
import streamlit as st
import pandas as pd
import numpy as np
import csv
import io
import tempfile
import os
import urllib.parse
from datetime import datetime
from fpdf import FPDF
from pathlib import Path

import qrcode
from PIL import Image as PILImage
from pymongo import MongoClient
from dotenv import load_dotenv

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

load_dotenv()


# ================== Page config ==================
st.set_page_config(page_title="Medical ChatBot", page_icon="🩺", layout="wide")


# ================== Dark / Light mode CSS ==================
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* ---- Dark Mode ---- */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e0e0e0;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #1a1a2e 100%);
    border-right: 1px solid #2a2a4a;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    background: transparent;
}
[data-testid="stHeader"] {
    background-color: rgba(15, 15, 26, 0.9);
    backdrop-filter: blur(10px);
}

/* Inputs */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {
    background-color: #1e1e3a !important;
    color: #e0e0e0 !important;
    border-color: #3a3a5c !important;
    border-radius: 8px !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e1e3a 0%, #2a2a4e 100%);
    border: 1px solid #3a3a5c;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 24px rgba(59, 130, 246, 0.15);
}
[data-testid="stMetricLabel"] { color: #9ca3af !important; }
[data-testid="stMetricValue"] { color: #e0e0e0 !important; }

/* Expander */
[data-testid="stExpander"] {
    background-color: #1e1e3a;
    border: 1px solid #3a3a5c;
    border-radius: 12px;
    transition: border-color 0.2s ease;
}
[data-testid="stExpander"]:hover {
    border-color: #4a4a6c;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #1a1a2e;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #9ca3af !important;
    border-radius: 10px;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background-color: #2a2a4e !important;
    color: #60a5fa !important;
    box-shadow: 0 2px 8px rgba(59, 130, 246, 0.2);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    color: white !important;
    border: none;
    border-radius: 10px;
    transition: all 0.3s ease;
    box-shadow: 0 2px 8px rgba(59, 130, 246, 0.3);
    font-weight: 500;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
}

/* Download button */
.stDownloadButton > button {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white !important;
    border: none;
    border-radius: 10px;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
    font-weight: 500;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4);
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
    border-radius: 8px;
}

/* Divider */
hr { border-color: #2a2a4a !important; }

/* Toggle */
[data-testid="stToggle"] label { color: #9ca3af !important; }

/* Subheader / text */
h1 { color: #f0f0f0 !important; }
h2, h3 { color: #e0e0e0 !important; }
h4, h5 { color: #d0d0d0 !important; }
p, li, span, label, .stMarkdown { color: #d0d0d0; }

/* Alert boxes */
.stAlert { border-radius: 10px; }

/* Scrollbar */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: #1a1a2e; }
::-webkit-scrollbar-thumb { background: #3a3a5c; border-radius: 4px; }

/* Caption text */
.stCaption, small { color: #6b7280 !important; }

/* Demographic note badge */
.demo-note {
    background: linear-gradient(135deg, #7c3aed15, #7c3aed08);
    border-left: 3px solid #7c3aed;
    padding: 10px 14px;
    border-radius: 0 10px 10px 0;
    margin: 6px 0;
    color: #c4b5fd;
    font-size: 0.9em;
    line-height: 1.4;
}

/* Top-disease rank badge */
.rank-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 14px;
    font-weight: 700;
    font-size: 0.8em;
    margin-right: 8px;
    letter-spacing: 0.5px;
}
.rank-1 { background: #3b82f620; color: #60a5fa; border: 1px solid #3b82f6; }
.rank-2 { background: #8b5cf620; color: #a78bfa; border: 1px solid #8b5cf6; }
.rank-3 { background: #6366f120; color: #818cf8; border: 1px solid #6366f1; }

/* QR section */
.qr-section {
    background: linear-gradient(135deg, #1e1e3a 0%, #2a2a4e 100%);
    border: 1px solid #3a3a5c;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin: 8px 0;
}
.qr-section a {
    color: #60a5fa;
    text-decoration: none;
    font-weight: 500;
}
.qr-section a:hover { text-decoration: underline; }

/* Info link card */
.info-link-card {
    background: linear-gradient(135deg, #0ea5e910, #3b82f610);
    border: 1px solid #3b82f640;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 8px 0;
}
.info-link-card a {
    color: #60a5fa;
    text-decoration: none;
    font-weight: 600;
}
.info-link-card a:hover { text-decoration: underline; }
</style>
"""

LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* ---- Light Mode ---- */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #f8fafc 0%, #e8f0fe 50%, #f0f4ff 100%);
    color: #1e293b;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%);
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    background: transparent;
}
[data-testid="stHeader"] {
    background-color: rgba(248, 250, 252, 0.9);
    backdrop-filter: blur(10px);
}

/* Inputs */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {
    border-radius: 8px !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.1);
}
[data-testid="stMetricLabel"] { color: #64748b !important; }
[data-testid="stMetricValue"] { color: #1e293b !important; }

/* Expander */
[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    transition: border-color 0.2s ease;
}
[data-testid="stExpander"]:hover {
    border-color: #cbd5e1;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #f1f5f9;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #64748b !important;
    border-radius: 10px;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background-color: #ffffff !important;
    color: #2563eb !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    color: white !important;
    border: none;
    border-radius: 10px;
    transition: all 0.3s ease;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25);
    font-weight: 500;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35);
}

/* Download button */
.stDownloadButton > button {
    background: linear-gradient(135deg, #059669 0%, #047857 100%);
    color: white !important;
    border: none;
    border-radius: 10px;
    box-shadow: 0 2px 8px rgba(5, 150, 105, 0.25);
    font-weight: 500;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(5, 150, 105, 0.35);
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #2563eb 0%, #7c3aed 50%, #ec4899 100%);
    border-radius: 8px;
}

/* Divider */
hr { border-color: #e2e8f0 !important; }

h1 { color: #0f172a !important; }
h2, h3 { color: #1e293b !important; }
h4, h5 { color: #334155 !important; }

/* Alert boxes */
.stAlert { border-radius: 10px; }

/* Demographic note badge */
.demo-note {
    background: linear-gradient(135deg, #ede9fe, #f5f3ff);
    border-left: 3px solid #7c3aed;
    padding: 10px 14px;
    border-radius: 0 10px 10px 0;
    margin: 6px 0;
    color: #5b21b6;
    font-size: 0.9em;
    line-height: 1.4;
}

/* Top-disease rank badge */
.rank-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 14px;
    font-weight: 700;
    font-size: 0.8em;
    margin-right: 8px;
    letter-spacing: 0.5px;
}
.rank-1 { background: #dbeafe; color: #1d4ed8; border: 1px solid #93c5fd; }
.rank-2 { background: #ede9fe; color: #6d28d9; border: 1px solid #c4b5fd; }
.rank-3 { background: #e0e7ff; color: #4338ca; border: 1px solid #a5b4fc; }

/* QR section */
.qr-section {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin: 8px 0;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}
.qr-section a {
    color: #2563eb;
    text-decoration: none;
    font-weight: 500;
}
.qr-section a:hover { text-decoration: underline; }

/* Info link card */
.info-link-card {
    background: linear-gradient(135deg, #eff6ff, #f0f9ff);
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 8px 0;
}
.info-link-card a {
    color: #1d4ed8;
    text-decoration: none;
    font-weight: 600;
}
.info-link-card a:hover { text-decoration: underline; }
</style>
"""


# ================== Paths ==================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
MASTER_DIR = BASE_DIR / "MasterData"

TRAIN_PATH = DATA_DIR / "Training.csv"
SEVERITY_PATH = MASTER_DIR / "Symptom_severity.csv"
DESC_PATH = MASTER_DIR / "symptom_Description.csv"
PREC_PATH = MASTER_DIR / "symptom_precaution.csv"
MED_PATH = MASTER_DIR / "otc_medications.csv"


# ================== Cache: load master files ==================
@st.cache_data
def load_masterdata(severity_path: str, desc_path: str, prec_path: str):
    severity = {}
    with open(severity_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                k = row[0].strip()
                v = row[1].strip()
                if k:
                    try:
                        severity[k] = int(v)
                    except:
                        severity[k] = 0

    desc = {}
    with open(desc_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                desc[row[0].strip()] = row[1].strip()

    prec = {}
    with open(prec_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5:
                prec[row[0].strip()] = [
                    row[1].strip(),
                    row[2].strip(),
                    row[3].strip(),
                    row[4].strip(),
                ]

    return severity, desc, prec


@st.cache_data
def load_otc_meds(med_path: str) -> pd.DataFrame:
    """
    Expected columns in otc_medications.csv:
    Medication, Uses, Notes, Symptoms

    Symptoms column = comma-separated symptom keys that match Training.csv columns.
    """
    df = pd.read_csv(med_path).fillna("")
    expected = ["Medication", "Uses", "Notes", "Symptoms"]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"otc_medications.csv missing columns: {missing_cols}. Expected columns: {expected}"
        )

    df["Symptoms"] = df["Symptoms"].apply(
        lambda x: [s.strip() for s in str(x).split(",") if s.strip()]
    )
    return df[expected]


# ================== Cache: train model (RandomForest fixed) ==================
@st.cache_resource
def train_rf_model(train_path: str):
    training = pd.read_csv(train_path)

    X = training.iloc[:, :-1].copy()
    y = training["prognosis"].copy()

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    feature_cols = list(X.columns)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, _, y_train, _ = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    rf = RandomForestClassifier(
        n_estimators=1000,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        max_features="sqrt",
        min_samples_leaf=1,
    )
    rf.fit(X_train, y_train)
    return rf, le, feature_cols


# ================== Helpers ==================
def build_input_vector(symptoms, feature_cols):
    x_vec = np.zeros(len(feature_cols), dtype=int)
    idx = {s: i for i, s in enumerate(feature_cols)}
    for s in symptoms:
        if s in idx:
            x_vec[idx[s]] = 1
    return x_vec


def predict_best(model, le, x_vec):
    proba = model.predict_proba([x_vec])[0]
    best_idx = int(np.argmax(proba))
    disease = le.inverse_transform([best_idx])[0]
    conf = float(proba[best_idx] * 100)
    return disease, conf


def predict_top3(model, le, x_vec):
    """Return top-3 (disease, confidence%) tuples sorted by probability."""
    proba = model.predict_proba([x_vec])[0]
    top3_idx = np.argsort(proba)[-3:][::-1]
    results = []
    for idx in top3_idx:
        disease = le.inverse_transform([int(idx)])[0]
        conf = float(proba[idx] * 100)
        results.append((disease, conf))
    return results


def calc_severity_score(symptoms, severity_dict):
    return sum(severity_dict.get(s, 0) for s in symptoms)


def severity_label(score):
    if score < 30:
        return "Mild"
    if score < 70:
        return "Moderate"
    return "Severe"


def severity_advice(severity_score, days, n_symptoms):
    impact = (severity_score * days) / (n_symptoms + 1)
    if impact > 13:
        return "High severity detected. Please consult a doctor immediately.", "error"
    return "Monitor symptoms and consult a doctor if symptoms persist or worsen.", "info"


def safe_filename(text: str, fallback: str = "Unknown"):
    if text is None:
        return fallback
    t = str(text).strip()
    if not t or t.lower() in {"null", "none", "nan"}:
        return fallback

    keep = []
    for ch in t:
        if ch.isalnum() or ch in ("_", "-", " "):
            keep.append(ch)
    out = "".join(keep).strip().replace(" ", "_")
    return out if out else fallback


# --------- OTC symptom cleaning / normalization ----------
def normalize_symptom_key(s: str) -> str:
    """Make OTC symptom keys match dataset style."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = s.replace(" ", "_")
    return s


def clean_otc_symptom_mapping(otc_df: pd.DataFrame, valid_symptoms: set[str]) -> pd.DataFrame:
    """
    Keep only symptom keys that exist in valid_symptoms.
    Drops rows that end up with zero valid symptoms.
    """
    df = otc_df.copy()

    # Normalize medication symptom keys
    df["Symptoms"] = df["Symptoms"].apply(
        lambda lst: [normalize_symptom_key(x) for x in lst if normalize_symptom_key(x)]
    )

    # Filter to valid symptoms
    df["Symptoms"] = df["Symptoms"].apply(lambda lst: [s for s in lst if s in valid_symptoms])

    # Drop medicines that no longer match any symptom
    df = df[df["Symptoms"].apply(len) > 0].copy()

    return df


def related_otc_top3(otc_df: pd.DataFrame, selected_symptoms: list[str]) -> pd.DataFrame:
    """Top 3 related OTC medicines (ONLY names)."""
    selected = set(selected_symptoms)

    m = otc_df["Symptoms"].apply(lambda lst: any(s in selected for s in lst))
    rel = otc_df.loc[m, ["Medication", "Symptoms"]].copy()

    if rel.empty:
        return rel[["Medication"]]

    rel["match_count"] = rel["Symptoms"].apply(lambda lst: sum(1 for s in lst if s in selected))
    rel = rel.sort_values(["match_count", "Medication"], ascending=[False, True])

    return rel.head(3)[["Medication"]]
# ------------------------------------------------------------


# ================== QR Code helpers ==================
def get_disease_info_url(disease_name: str) -> str:
    """Build a MedlinePlus search URL for a disease name."""
    query = urllib.parse.quote_plus(disease_name.strip())
    return f"https://medlineplus.gov/search?query={query}"


def generate_qr_image(url: str, box_size: int = 6) -> PILImage.Image:
    """Generate a QR code PIL image for the given URL."""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box_size,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def qr_image_bytes(url: str, box_size: int = 6) -> bytes:
    """Return QR code as PNG bytes for Streamlit display."""
    img = generate_qr_image(url, box_size)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ================== Age/Sex demographic flags ==================
AGE_SEX_FLAGS: dict[str, list[tuple]] = {
    "Heart attack": [
        (lambda a, s: a < 30, "Heart attacks are uncommon under age 30 — consider alternative diagnoses."),
        (lambda a, s: s == "Male" and a >= 45, "Males 45+ are at elevated risk for heart disease."),
        (lambda a, s: s == "Female" and a >= 55, "Risk for heart disease rises in women after age 55."),
    ],
    "Cervical spondylosis": [
        (lambda a, s: a < 30, "Cervical spondylosis is rare under 30 — usually age-related degeneration."),
        (lambda a, s: a >= 50, "Common in patients 50+ due to age-related wear on spinal discs."),
    ],
    "Osteoarthristis": [
        (lambda a, s: a < 40, "Osteoarthritis is uncommon before 40 unless post-injury."),
        (lambda a, s: s == "Female" and a >= 50, "More prevalent in women after menopause."),
    ],
    "Hyperthyroidism": [
        (lambda a, s: s == "Female", "Hyperthyroidism is 5-10x more common in women."),
    ],
    "Hypothyroidism": [
        (lambda a, s: s == "Female", "Hypothyroidism is significantly more common in women."),
        (lambda a, s: a >= 60, "Risk increases with age, especially after 60."),
    ],
    "Urinary tract infection": [
        (lambda a, s: s == "Female", "UTIs are much more common in women due to anatomy."),
        (lambda a, s: s == "Male" and a < 50, "UTIs are uncommon in young males — consider evaluation."),
    ],
    "Migraine": [
        (lambda a, s: s == "Female" and 15 <= a <= 55, "Migraines are 3x more common in women of reproductive age."),
    ],
    "Varicose veins": [
        (lambda a, s: s == "Female", "More common in women, especially during/after pregnancy."),
        (lambda a, s: a >= 50, "Risk increases with age as vein valves weaken."),
    ],
    "Acne": [
        (lambda a, s: a >= 35, "Adult acne after 35 may indicate hormonal imbalance — consult a dermatologist."),
        (lambda a, s: 12 <= a <= 24, "Most common in adolescents and young adults."),
    ],
    "Diabetes ": [
        (lambda a, s: a < 18, "In children/teens this may be Type 1 diabetes — specialist evaluation needed."),
        (lambda a, s: a >= 45, "Type 2 diabetes risk increases significantly after age 45."),
    ],
    "Hepatitis B": [
        (lambda a, s: a < 5, "Chronic hepatitis B risk is highest when infected in early childhood."),
    ],
    "Jaundice": [
        (lambda a, s: a < 1, "Neonatal jaundice is very common and usually benign."),
    ],
    "Paralysis (brain hemorrhage)": [
        (lambda a, s: a >= 60, "Risk of hemorrhagic stroke increases significantly after 60."),
        (lambda a, s: a < 30, "Brain hemorrhage under 30 is rare — consider congenital or traumatic causes."),
    ],
}


def get_demographic_notes(disease: str, age: int, sex: str) -> list[str]:
    """Return list of relevant demographic notes for a disease given patient age/sex."""
    notes = []
    if disease in AGE_SEX_FLAGS:
        for condition_fn, note_text in AGE_SEX_FLAGS[disease]:
            try:
                if condition_fn(age, sex):
                    notes.append(note_text)
            except Exception:
                pass
    return notes


def _safe_latin1(text: str) -> str:
    """Sanitize text for FPDF's latin-1 encoding.
    Replaces common Unicode characters with ASCII equivalents."""
    replacements = {
        "\u2014": "--",   # em dash
        "\u2013": "-",    # en dash
        "\u2018": "'",    # left single quote
        "\u2019": "'",    # right single quote
        "\u201c": '"',    # left double quote
        "\u201d": '"',    # right double quote
        "\u2026": "...",  # ellipsis
        "\u2022": "*",    # bullet
        "\u00b7": ".",    # middle dot
    }
    for uchar, replacement in replacements.items():
        text = text.replace(uchar, replacement)
    return text.encode("latin-1", errors="replace").decode("latin-1")


# ================== PDF report generation ==================
def generate_pdf_report(
    name, age, sex, symptoms, days,
    top3_results,
    description_dict, precaution_dict,
    severity_score,
    related_meds_df: pd.DataFrame,
):
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 12, "Medical ChatBot - Consultation Report", ln=True, align="C")
    pdf.ln(6)

    # Divider line
    pdf.set_draw_color(59, 130, 246)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # Patient info
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Patient Information", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, _safe_latin1(f"Name: {name}"), ln=True)
    pdf.cell(0, 7, f"Age: {age}   |   Sex: {sex}", ln=True)
    pdf.cell(0, 7, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 7, f"Duration: {days} days", ln=True)
    pdf.cell(0, 7, f"Severity Score: {severity_score}", ln=True)
    pdf.ln(3)

    # Symptoms
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Reported Symptoms:", ln=True)
    pdf.set_font("Arial", "", 11)
    for s in symptoms:
        pdf.cell(0, 6, _safe_latin1(f"  - {s}"), ln=True)

    pdf.ln(4)

    # Divider
    pdf.set_draw_color(200, 200, 200)
    pdf.set_line_width(0.3)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # Differential diagnosis
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 9, "Differential Diagnosis (Top 3)", ln=True)
    pdf.ln(2)

    for rank, (disease, conf) in enumerate(top3_results, 1):
        desc_text = description_dict.get(disease, "No description available.")
        precautions = precaution_dict.get(disease, ["No specific precautions listed."])

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, _safe_latin1(f"#{rank}  {disease}  ({conf:.1f}% confidence)"), ln=True)

        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(0, 5, _safe_latin1(f"Description: {desc_text}"))
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, "Precautions:", ln=True)
        for i, p in enumerate(precautions, 1):
            pdf.cell(0, 5, _safe_latin1(f"   {i}. {p}"), ln=True)

        # Demographic notes
        demo_notes = get_demographic_notes(disease, age, sex)
        if demo_notes:
            pdf.set_font("Arial", "I", 9)
            for note in demo_notes:
                pdf.cell(0, 5, _safe_latin1(f"   * {note}"), ln=True)

        pdf.ln(3)

    # QR Code for top prediction
    top_disease = top3_results[0][0]
    info_url = get_disease_info_url(top_disease)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Learn More (Scan QR Code):", ln=True)
    pdf.set_font("Arial", "", 9)
    pdf.cell(0, 5, f"MedlinePlus: {info_url}", ln=True)
    pdf.ln(2)

    # Generate QR and embed in PDF
    qr_tmp = None
    try:
        qr_img = generate_qr_image(info_url, box_size=5)
        qr_tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        qr_img.save(qr_tmp.name, format="PNG")
        qr_tmp.close()

        # Center the QR image
        qr_x = (210 - 35) / 2  # A4 width = 210mm, QR ~35mm
        pdf.image(qr_tmp.name, x=qr_x, w=35)
        pdf.ln(4)
    except Exception:
        pdf.cell(0, 5, "(QR code could not be generated)", ln=True)
    finally:
        if qr_tmp and os.path.exists(qr_tmp.name):
            os.unlink(qr_tmp.name)

    # Divider
    pdf.set_draw_color(200, 200, 200)
    pdf.set_line_width(0.3)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # OTC Medicines
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Related OTC Medicines (Top 3):", ln=True)
    pdf.set_font("Arial", "", 11)
    if related_meds_df is None or related_meds_df.empty:
        pdf.multi_cell(0, 5, "- No related OTC medicines found for selected symptoms.")
    else:
        for _, row in related_meds_df.iterrows():
            pdf.multi_cell(0, 5, _safe_latin1(f"- {row['Medication']}"))

    pdf.ln(6)

    # Disclaimer
    pdf.set_draw_color(220, 50, 50)
    pdf.set_line_width(0.5)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Arial", "I", 9)
    pdf.multi_cell(
        0, 5,
        "DISCLAIMER: This report is AI-generated for educational purposes only. "
        "It is NOT a medical diagnosis. Always consult a licensed healthcare professional "
        "for medical advice, diagnosis, or treatment."
    )

    return pdf.output(dest="S").encode("latin1")


# ================== MongoDB Setup ==================
@st.cache_resource
def init_mongodb():
    username = os.getenv("MONGO_USERNAME")
    password = os.getenv("MONGO_PASSWORD")
    host = os.getenv("MONGO_HOST")
    app_name = os.getenv("MONGO_APP_NAME", "")
    if all([username, password, host]):
        try:
            encoded_pw = urllib.parse.quote_plus(password)
            uri = f"mongodb+srv://{username}:{encoded_pw}@{host}/?appName={app_name}"
            client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            client.server_info()  # verify connection
            db = client["ai_healthcare"]
            return db["chat_history"]
        except Exception as e:
            print(f"MongoDB Connection Error: {e}")
    return None

history_collection = init_mongodb()


def load_history_from_db():
    """Load past consultations from MongoDB."""
    if history_collection is not None:
        try:
            docs = list(history_collection.find(
                {"_test": {"$ne": True}},
                {"_id": 0}
            ).sort("date", -1).limit(20))
            return list(reversed(docs))
        except Exception:
            pass
    return []


def save_history_to_db(record):
    """Save a consultation record to MongoDB."""
    if history_collection is not None:
        try:
            history_collection.insert_one(record.copy())
        except Exception as e:
            st.toast(f"Could not save to cloud: {e}", icon="⚠️")


# ================== Validate required files ==================
missing = [p for p in [TRAIN_PATH, SEVERITY_PATH, DESC_PATH, PREC_PATH, MED_PATH] if not p.exists()]
if missing:
    st.error("Missing required file(s):\n" + "\n".join(str(p) for p in missing))
    st.stop()


# ================== Load model & data ==================
severity_dict, description_dict, precaution_dict = load_masterdata(
    str(SEVERITY_PATH), str(DESC_PATH), str(PREC_PATH)
)

otc_df = load_otc_meds(str(MED_PATH))
model, le, feature_cols = train_rf_model(str(TRAIN_PATH))

# Valid symptoms = Training.csv columns
valid_symptoms = set(feature_cols)

# Clean OTC mapping so it only contains valid symptom keys
otc_df = clean_otc_symptom_mapping(otc_df, valid_symptoms)


# ================== Session state defaults ==================
if "history" not in st.session_state:
    st.session_state.history = load_history_from_db()
if "name" not in st.session_state:
    st.session_state.name = ""
if "symptoms" not in st.session_state:
    st.session_state.symptoms = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True


# ================== Sidebar ==================
with st.sidebar:
    st.header("📋 History")
    st.caption("Model: Random Forest · 1000 estimators")

    # MongoDB status
    if history_collection is not None:
        st.success("☁️ Cloud DB connected", icon="✅")
    else:
        st.warning("💾 Local only (no DB)", icon="⚠️")

    if st.session_state.history:
        for rec in reversed(st.session_state.history[-10:]):
            pred_name = rec.get("pred", rec.get("top1", "Unknown"))
            conf_val = rec.get("conf", 0.0)
            with st.expander(f"{rec['date']} • {pred_name} ({conf_val:.1f}%)"):
                st.write("**Name:**", rec.get("name", "Unknown"))
                st.write("**Age:**", rec.get("age", "N/A"), "  |  **Sex:**", rec.get("sex", "N/A"))
                st.write("**Days:**", rec.get("days", "N/A"))
                st.write("**Symptoms:**", ", ".join(rec.get("symptoms", [])))
                sev = rec.get("severity", "N/A")
                sev_text = rec.get("severity_text", "")
                st.write("**Severity:**", f"{sev} ({sev_text})" if sev_text else str(sev))
    else:
        st.info("No consultations yet.")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔄", use_container_width=True, help="Refresh history from cloud"):
            st.session_state.history = load_history_from_db()
            st.rerun()
    with c2:
        if st.button("🧹", use_container_width=True, help="Clear all history"):
            st.session_state.history = []
            if history_collection is not None:
                try:
                    history_collection.delete_many({})
                except Exception:
                    pass
            st.rerun()
    with c3:
        # Export history as CSV
        if st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            # Convert symptoms list to comma-separated string for CSV
            if "symptoms" in history_df.columns:
                history_df["symptoms"] = history_df["symptoms"].apply(
                    lambda x: ", ".join(x) if isinstance(x, list) else str(x)
                )
            csv_data = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥",
                data=csv_data,
                file_name=f"consultation_history_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
                help="Download history as CSV",
            )
        else:
            st.button("📥", use_container_width=True, disabled=True, help="No history to export")

    st.markdown("---")

    # Dark mode toggle
    dark_mode = st.toggle(
        "🌙 Dark Mode",
        value=st.session_state.dark_mode,
        key="dark_mode_toggle",
    )
    st.session_state.dark_mode = dark_mode

    st.markdown("---")
    st.caption("⚕️ Educational tool only. Not medical advice.")


# ================== Inject theme CSS ==================
st.markdown(DARK_CSS if st.session_state.dark_mode else LIGHT_CSS, unsafe_allow_html=True)


# ================== Main UI ==================
st.title("🩺 Medical ChatBot")

col1, col2 = st.columns([1, 2], vertical_alignment="top")

with col1:
    st.subheader("👤 Patient")
    name = st.text_input(
        "Your name",
        value=st.session_state.name,
        placeholder="Enter name (optional)",
    )

    # ---- Age & Sex inputs ----
    age_col, sex_col = st.columns(2)
    with age_col:
        age = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)
    with sex_col:
        sex = st.selectbox("Sex", options=["Male", "Female", "Other"], index=0)

    st.subheader("📅 Duration")
    days = st.number_input("How many days?", min_value=1, max_value=365, value=1, step=1)

    show_meds = st.toggle("Show related OTC medicines", value=True)

    if st.button("🔁 Reset", use_container_width=True):
        st.session_state.name = ""
        st.session_state.symptoms = []
        st.rerun()

with col2:
    st.subheader("🧾 Symptoms")
    symptoms = st.multiselect(
        "Select your symptoms (type to search):",
        options=sorted(feature_cols),
        default=st.session_state.symptoms,
    )
    st.caption("Tip: type in the box to filter symptoms quickly.")

st.markdown("---")

analyze = st.button(
    "✅ Analyze",
    type="primary",
    use_container_width=True,
    disabled=(len(symptoms) == 0),
)

if analyze:
    st.session_state.name = name
    st.session_state.symptoms = symptoms

    x_vec = build_input_vector(symptoms, feature_cols)

    # ---- Top-3 differential diagnosis ----
    top3 = predict_top3(model, le, x_vec)
    best_disease, best_conf = top3[0]

    sev_score = calc_severity_score(symptoms, severity_dict)
    sev_text = severity_label(sev_score)

    # ---- Summary metrics ----
    st.subheader("📌 Results")
    a, b, c = st.columns(3)
    a.metric("Best Match", best_disease)
    b.metric("Confidence", f"{best_conf:.1f}%")
    c.metric("Severity", f"{sev_score} ({sev_text})")
    st.progress(min(sev_score / 100.0, 1.0))

    advice_text, advice_kind = severity_advice(sev_score, int(days), len(symptoms))
    getattr(st, advice_kind)(advice_text)

    # ---- Demographic notes for best match ----
    demo_notes = get_demographic_notes(best_disease, age, sex)
    if demo_notes:
        for note in demo_notes:
            st.markdown(f'<div class="demo-note">👤 {note}</div>', unsafe_allow_html=True)

    # ---- Differential Diagnosis Tabs (top 3) ----
    st.subheader("🔬 Differential Diagnosis — Top 3")

    rank_icons = ["🥇", "🥈", "🥉"]
    tab_names = [
        f"{rank_icons[i]}  {top3[i][0]}  ({top3[i][1]:.1f}%)"
        for i in range(len(top3))
    ]
    tabs = st.tabs(tab_names)

    for i, tab in enumerate(tabs):
        disease_name, disease_conf = top3[i]
        desc_text = description_dict.get(disease_name, "No description available.")
        precautions = precaution_dict.get(disease_name, ["No specific precautions listed."])
        rank_class = f"rank-{i + 1}"

        with tab:
            st.markdown(
                f'<span class="rank-badge {rank_class}">#{i + 1}</span>'
                f"<strong>{disease_name}</strong> — Confidence: <strong>{disease_conf:.1f}%</strong>",
                unsafe_allow_html=True,
            )
            st.progress(min(disease_conf / 100.0, 1.0))

            # Demographic notes per disease
            d_notes = get_demographic_notes(disease_name, age, sex)
            if d_notes:
                for note in d_notes:
                    st.markdown(
                        f'<div class="demo-note">👤 {note}</div>',
                        unsafe_allow_html=True,
                    )

            with st.expander("📝 Description", expanded=(i == 0)):
                st.write(desc_text)

            with st.expander("📋 Precautions", expanded=(i == 0)):
                for j, p in enumerate(precautions, 1):
                    st.write(f"{j}. {p}")

            # Disease info link + QR
            info_url = get_disease_info_url(disease_name)
            st.markdown(
                f'<div class="info-link-card">'
                f'🔗 <a href="{info_url}" target="_blank">Learn more about {disease_name} on MedlinePlus →</a>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # ---- QR Code display for top prediction ----
    st.subheader("📱 QR Code — Quick Reference")
    top_url = get_disease_info_url(best_disease)

    qr_col1, qr_col2 = st.columns([1, 2])
    with qr_col1:
        qr_bytes = qr_image_bytes(top_url, box_size=8)
        st.image(qr_bytes, caption=f"Scan for: {best_disease}", width=200)
    with qr_col2:
        st.markdown(
            f'<div class="qr-section">'
            f"<h4 style='margin:0 0 8px 0;'>📖 {best_disease}</h4>"
            f'<p>Scan the QR code or click the link below to read more about this condition on MedlinePlus.</p>'
            f'<a href="{top_url}" target="_blank">🌐 {top_url}</a>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # ---- OTC Medicines ----
    related3 = related_otc_top3(otc_df, symptoms)

    if show_meds:
        st.subheader("💊 Related Medicines")
        st.warning(
            "General information only — not a prescription. Follow the label and consult a doctor/pharmacist."
        )
        if related3.empty:
            st.info("It is a common disease. Don't worry about it.")
        else:
            st.dataframe(related3, hide_index=True)

    # ---- History ----
    history_record = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "name": name.strip() if name else "Unknown",
        "age": int(age),
        "sex": sex,
        "symptoms": symptoms.copy(),
        "days": int(days),
        "pred": best_disease,
        "conf": float(best_conf),
        "severity": int(sev_score),
        "severity_text": sev_text,
    }
    st.session_state.history.append(history_record)
    save_history_to_db(history_record)

    # ---- PDF Report ----
    st.subheader("📄 Download PDF Report")
    st.caption("Includes differential diagnosis, demographic notes, and a QR code for the top prediction.")

    pdf_bytes = generate_pdf_report(
        name=name.strip() if name else "Unknown",
        age=int(age),
        sex=sex,
        symptoms=symptoms,
        days=int(days),
        top3_results=top3,
        description_dict=description_dict,
        precaution_dict=precaution_dict,
        severity_score=sev_score,
        related_meds_df=related3,
    )

    safe_name = safe_filename(name, fallback="Unknown")
    filename = f"health_report_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    st.download_button(
        "📥 Download PDF Report",
        data=pdf_bytes,
        file_name=filename,
        mime="application/pdf",
        use_container_width=True,
    )

st.markdown("---")
with st.expander("⚠️ Medical Disclaimer"):
    st.write(
        "This tool is for informational/educational purposes only. "
        "It is not a substitute for professional medical advice, diagnosis, or treatment. "
        "If you have severe symptoms or an emergency, seek medical care immediately."
    )
