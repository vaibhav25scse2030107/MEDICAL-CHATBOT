# app.py
import os
import urllib.parse
import streamlit as st
import pandas as pd
import numpy as np
import csv
from datetime import datetime
from fpdf import FPDF
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# ------------------ Page config ------------------
st.set_page_config(page_title="AI Healthcare ChatBot", page_icon="🩺", layout="wide")

# ------------------ MongoDB Setup ------------------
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


# ------------------ Caching: load files ------------------
@st.cache_data
def load_masterdata():
    severity = {}
    with open("MasterData/Symptom_severity.csv") as f:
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
    with open("MasterData/symptom_Description.csv") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                desc[row[0].strip()] = row[1].strip()

    prec = {}
    with open("MasterData/symptom_precaution.csv") as f:
        for row in csv.reader(f):
            if len(row) >= 5:
                prec[row[0].strip()] = [row[1].strip(), row[2].strip(), row[3].strip(), row[4].strip()]

    return severity, desc, prec


# ------------------ Caching: train model (Logistic Regression) ------------------
@st.cache_resource
def train_lr_model():
    training = pd.read_csv("Data/Training.csv")
    X = training.iloc[:, :-1].copy()
    y = training["prognosis"].copy()

    # enforce numeric 0/1
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    feature_cols = list(X.columns)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, _, y_train, _ = train_test_split(
        X, y_enc, test_size=0.33, random_state=42, stratify=y_enc
    )

    model = Pipeline([
        ("clf", LogisticRegression(max_iter=4000, solver="lbfgs"))
    ])
    model.fit(X_train, y_train)

    return model, le, feature_cols, training


# ------------------ Helpers ------------------
def build_input_vector(symptoms, feature_cols):
    x_vec = np.zeros(len(feature_cols), dtype=int)
    idx = {s: i for i, s in enumerate(feature_cols)}
    for s in symptoms:
        if s in idx:
            x_vec[idx[s]] = 1
    return x_vec


def topk_predictions(model, le, x_vec, k=3):
    proba = model.predict_proba([x_vec])[0]
    top_idx = np.argsort(proba)[::-1][:k]
    diseases = le.inverse_transform(top_idx)
    confs = proba[top_idx] * 100
    return list(zip(diseases, confs))


def calc_severity_score(symptoms, severity_dict):
    return sum(severity_dict.get(s, 0) for s in symptoms)


def severity_label(score):
    # dataset-specific heuristic
    if score < 30:
        return "Mild", "success"
    if score < 70:
        return "Moderate", "warning"
    return "Severe", "error"


def severity_advice(severity_score, days, n_symptoms):
    impact = (severity_score * days) / (n_symptoms + 1)
    if impact > 13:
        return "⚠️ High severity detected. Please consult a doctor immediately."
    return "ℹ️ Monitor symptoms and consult a doctor if symptoms persist or worsen."


# ------------------ Age/Sex Demographic Flags ------------------
AGE_SEX_FLAGS = {
    "Heart attack": [
        (lambda a, s: a < 30, "Heart attacks are uncommon under age 30 - consider alternative diagnoses."),
        (lambda a, s: s == "Male" and a >= 45, "Males 45+ are at elevated risk for heart disease."),
        (lambda a, s: s == "Female" and a >= 55, "Risk for heart disease rises in women after age 55."),
    ],
    "Cervical spondylosis": [
        (lambda a, s: a < 30, "Cervical spondylosis is rare under 30 - usually age-related degeneration."),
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
        (lambda a, s: s == "Male" and a < 50, "UTIs are uncommon in young males - consider evaluation."),
    ],
    "Migraine": [
        (lambda a, s: s == "Female" and 15 <= a <= 55, "Migraines are 3x more common in women of reproductive age."),
    ],
    "Varicose veins": [
        (lambda a, s: s == "Female", "More common in women, especially during/after pregnancy."),
        (lambda a, s: a >= 50, "Risk increases with age as vein valves weaken."),
    ],
    "Acne": [
        (lambda a, s: a >= 35, "Adult acne after 35 may indicate hormonal imbalance - consult a dermatologist."),
        (lambda a, s: 12 <= a <= 24, "Most common in adolescents and young adults."),
    ],
    "Diabetes ": [
        (lambda a, s: a < 18, "In children/teens this may be Type 1 diabetes - specialist evaluation needed."),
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
        (lambda a, s: a < 30, "Brain hemorrhage under 30 is rare - consider congenital or traumatic causes."),
    ],
}


def get_demographic_notes(disease, age, sex):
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


def generate_pdf_report(name, age, sex, symptoms, days, top_preds, description, precautions, severity_score):
    best_disease, best_conf = top_preds[0]

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "AI Healthcare ChatBot - Consultation Report", ln=True, align="C")
    pdf.ln(8)

    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, f"Patient Name: {name}", ln=True)
    pdf.cell(0, 8, f"Age: {age}   |   Sex: {sex}", ln=True)
    pdf.cell(0, 8, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 8, f"Duration: {days} days", ln=True)
    pdf.cell(0, 8, f"Severity Score: {severity_score}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Symptoms:", ln=True)
    pdf.set_font("Arial", "", 12)
    for s in symptoms:
        pdf.cell(0, 6, f"- {s}", ln=True)

    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Top Predictions:", ln=True)
    pdf.set_font("Arial", "", 12)
    for d, c in top_preds:
        pdf.cell(0, 6, f"- {d}: {c:.1f}%", ln=True)

    pdf.ln(2)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, f"Best Match: {best_disease} ({best_conf:.1f}%)", ln=True)

    # Demographic notes in PDF
    demo_notes = get_demographic_notes(best_disease, age, sex)
    if demo_notes:
        pdf.ln(2)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Demographic Notes:", ln=True)
        pdf.set_font("Arial", "I", 10)
        for note in demo_notes:
            clean = note.encode("latin-1", errors="replace").decode("latin-1")
            pdf.cell(0, 6, f"  * {clean}", ln=True)

    pdf.ln(2)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Description:", ln=True)
    pdf.set_font("Arial", "", 12)
    pdf.multi_cell(0, 6, description)

    pdf.ln(2)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Precautions:", ln=True)
    pdf.set_font("Arial", "", 12)
    for i, p in enumerate(precautions, 1):
        pdf.cell(0, 6, f"{i}. {p}", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "I", 10)
    pdf.multi_cell(0, 5, "Disclaimer: AI-generated output. Not a medical diagnosis. Consult a licensed doctor.")

    return pdf.output(dest="S").encode("latin1")


# ------------------ Load model & master data ------------------
model, le, feature_cols, _training_df = train_lr_model()
severity_dict, description_dict, precaution_dict = load_masterdata()


# ------------------ Sidebar: history ------------------
with st.sidebar:
    st.header("📋 Consultation History")

    if "history" not in st.session_state:
        st.session_state.history = load_history_from_db()

    if st.session_state.history:
        for rec in reversed(st.session_state.history[-7:]):
            with st.expander(f"{rec['date']} - {rec['top1']} ({rec['conf']:.1f}%)"):
                st.write("**Name:**", rec["name"])
                st.write("**Days:**", rec["days"])
                st.write("**Symptoms:**", ", ".join(rec["symptoms"]))
                st.write("**Severity:**", rec["severity"])
    else:
        st.info("No consultations yet.")

    st.markdown("---")
    st.caption("AI Healthcare ChatBot (Logistic Regression)")


# ------------------ Main UI ------------------
st.title("🩺 AI Healthcare ChatBot")
st.write("Select symptoms, duration, and get predicted conditions with confidence + precautions.")

colA, colB = st.columns([1, 2])

with colA:
    st.subheader("👤 Patient")
    name = st.text_input("Your name", value=st.session_state.get("name", ""))
    age = st.number_input("Age", min_value=1, max_value=120, value=25, step=1)
    sex = st.selectbox("Sex", options=["Male", "Female", "Other"])

    st.subheader("📅 Duration")
    days = st.number_input("How many days?", min_value=1, max_value=365, value=1, step=1)

    st.subheader("⚙️ Options")
    topk = st.slider("Show Top-K predictions", min_value=1, max_value=5, value=3)

with colB:
    st.subheader("🧾 Symptoms")
    # Better selection than add/remove: multiselect is the cleanest in Streamlit
    symptoms = st.multiselect(
        "Select your symptoms (type to search):",
        options=sorted(feature_cols),
        default=st.session_state.get("symptoms", [])
    )

    st.caption("Tip: start typing to quickly filter symptoms.")


st.markdown("---")

analyze = st.button("✅ Analyze", type="primary", use_container_width=True, disabled=(len(symptoms) == 0))

if analyze:
    st.session_state.name = name
    st.session_state.symptoms = symptoms

    x_vec = build_input_vector(symptoms, feature_cols)
    top_preds = topk_predictions(model, le, x_vec, k=topk)

    best_disease, best_conf = top_preds[0]

    sev_score = calc_severity_score(symptoms, severity_dict)
    sev_text, sev_kind = severity_label(sev_score)

    # severity progress bar (rough scale)
    sev_percent = min(sev_score / 100.0, 1.0)

    st.subheader("📌 Results")

    r1, r2, r3 = st.columns(3)
    r1.metric("Best Match", best_disease)
    r2.metric("Confidence", f"{best_conf:.1f}%")
    r3.metric("Severity Score", f"{sev_score} ({sev_text})")

    st.progress(sev_percent)

    advice_text = severity_advice(sev_score, days, len(symptoms))
    if "High severity" in advice_text:
        st.error(advice_text)
    else:
        st.info(advice_text)

    st.subheader("📊 Top Predictions")
    pred_df = pd.DataFrame(top_preds, columns=["Disease", "Confidence (%)"])
    pred_df["Confidence (%)"] = pred_df["Confidence (%)"].map(lambda v: round(v, 2))
    st.dataframe(pred_df, use_container_width=True, hide_index=True)

    # Demographic notes
    demo_notes = get_demographic_notes(best_disease, age, sex)
    if demo_notes:
        st.subheader("🧬 Demographic Notes")
        for note in demo_notes:
            st.info(f"📋 {note}")

    st.subheader("📝 Description")
    desc_text = description_dict.get(best_disease, "No description available.")
    st.write(desc_text)

    st.subheader("📋 Precautions")
    precautions = precaution_dict.get(best_disease, ["No specific precautions listed."])
    for i, p in enumerate(precautions, 1):
        st.write(f"{i}. {p}")

    # Save history
    history_record = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "name": name or "Unknown",
        "age": int(age),
        "sex": sex,
        "symptoms": symptoms.copy(),
        "days": int(days),
        "top1": best_disease,
        "conf": float(best_conf),
        "severity": int(sev_score)
    }
    st.session_state.history.append(history_record)

    if history_collection is not None:
        try:
            history_collection.insert_one(history_record.copy())
        except Exception as e:
            st.error(f"Failed to save history to MongoDB: {e}")

    st.subheader("📄 Download PDF Report")
    pdf_bytes = generate_pdf_report(
        name=name or "Unknown",
        age=int(age),
        sex=sex,
        symptoms=symptoms,
        days=int(days),
        top_preds=top_preds,
        description=desc_text,
        precautions=precautions,
        severity_score=sev_score
    )

    st.download_button(
        "📥 Download PDF",
        data=pdf_bytes,
        file_name=f"health_report_{(name or 'Unknown').replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True
    )

st.markdown("---")
with st.expander("⚠️ Medical Disclaimer"):
    st.write(
        "This tool is for informational/educational purposes only. "
        "It is not a substitute for professional medical advice, diagnosis, or treatment. "
        "If you have severe symptoms or an emergency, seek medical care immediately."
    )