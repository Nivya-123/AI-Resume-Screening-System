from flask import Flask, render_template, request, redirect, url_for, session
import os
import joblib
import pdfplumber
from docx import Document

app = Flask(__name__)
app.secret_key = "supersecretkey"

# Load model and vectorizer
model = joblib.load("models/resume_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# Extract text from PDF
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# Extract text from DOCX
def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join([para.text for para in doc.paragraphs])


# LOGIN PAGE
@app.route("/")
def login():
    return render_template("login.html")


# LOGIN CHECK
@app.route("/login", methods=["POST"])
def login_user():
    username = request.form["username"]
    password = request.form["password"]

    # Simple demo login
    if username == "admin" and password == "1234":
        session["user"] = username
        return redirect(url_for("home"))
    else:
        return "Invalid Credentials"


# HOME PAGE (Resume Upload)
@app.route("/home")
def home():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")


# PREDICTION
@app.route("/predict", methods=["POST"])
def predict():
    if "resume" not in request.files:
        return "No file uploaded"

    file = request.files["resume"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    if file.filename.endswith(".pdf"):
        text = extract_text_from_pdf(filepath)
    elif file.filename.endswith(".docx"):
        text = extract_text_from_docx(filepath)
    else:
        return "Unsupported file format"

    transformed_text = vectorizer.transform([text])
    prediction = model.predict(transformed_text)[0]

    try:
        probabilities = model.decision_function(transformed_text)
        confidence = round(max(probabilities[0]) * 100, 2)
    except:
        confidence = "N/A"

    return render_template("result.html", prediction=prediction, confidence=confidence)


# LOGOUT
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)