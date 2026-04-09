import csv
import io
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
from flask import Flask, redirect, render_template, request, url_for


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fake_job_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

# You can paste your Gemini API key here directly if you want to keep it in code.
# Example: GEMINI_API_KEY = "AIzaSy..."
GEMINI_API_KEY = "AIzaSyB5J_SRvQGDAEsiCWKGd7k79IlyyidSwpw"
if not GEMINI_API_KEY:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

TRUSTED_DOMAINS = {
    "linkedin.com",
    "indeed.com",
    "glassdoor.com",
    "naukri.com",
    "monster.com",
    "ziprecruiter.com",
    "wellfound.com",
}

SUSPICIOUS_TERMS = {
    "urgent hiring",
    "easy money",
    "no experience needed",
    "quick cash",
    "telegram",
    "whatsapp",
    "investment required",
    "pay registration fee",
    "work from home and earn",
}

COMPANY_RED_FLAGS = {
    "unknown",
    "confidential",
    "not disclosed",
    "n/a",
    "none",
}

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


def normalize_text(value):
    return str(value or "").strip()


def extract_domain(url):
    url = normalize_text(url)
    if not url:
        return ""
    if "://" not in url:
        url = f"https://{url}"
    parsed = urlparse(url)
    domain = parsed.netloc.lower().replace("www.", "")
    return domain


def parse_uploaded_job(file_storage):
    if not file_storage or not file_storage.filename:
        return {}

    suffix = Path(file_storage.filename).suffix.lower()
    raw_bytes = file_storage.read()
    text = raw_bytes.decode("utf-8", errors="ignore")

    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            payload = payload[0] if payload else {}
        if not isinstance(payload, dict):
            raise ValueError("JSON file must contain one job object or a list of job objects.")
        return payload

    if suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise ValueError("CSV file is empty.")
        return rows[0]

    if suffix == ".txt":
        return {"description": text}

    raise ValueError("Unsupported file format. Use TXT, CSV, or JSON.")


def get_job_payload(form, file_storage):
    payload = {
        "title": form.get("title", ""),
        "company_name": form.get("company_name", ""),
        "company_url": form.get("company_url", ""),
        "description": form.get("text", ""),
        "requirements": form.get("requirements", ""),
        "benefits": form.get("benefits", ""),
        "location": form.get("location", ""),
    }

    uploaded_payload = parse_uploaded_job(file_storage) if file_storage else {}

    field_aliases = {
        "title": ["title", "job_title", "role"],
        "company_name": ["company_name", "company", "organization"],
        "company_url": ["company_url", "url", "source_url", "job_url", "link"],
        "description": ["description", "job_description", "text", "content"],
        "requirements": ["requirements", "skills", "job_requirements"],
        "benefits": ["benefits", "perks"],
        "location": ["location", "city", "country"],
    }

    for target_field, aliases in field_aliases.items():
        current_value = normalize_text(payload.get(target_field))
        if current_value:
            continue
        for alias in aliases:
            uploaded_value = normalize_text(uploaded_payload.get(alias, ""))
            if uploaded_value:
                payload[target_field] = uploaded_value
                break

    if not normalize_text(payload["description"]):
        raise ValueError("Provide a job description or upload a TXT/CSV/JSON file.")

    return payload


def build_model_text(job):
    return " ".join(
        [
            normalize_text(job.get("title")),
            normalize_text(job.get("description")),
            normalize_text(job.get("requirements")),
            normalize_text(job.get("benefits")),
            normalize_text(job.get("company_name")),
        ]
    ).strip()


def analyze_text_score(job_text):
    vect = vectorizer.transform([job_text])
    fake_probability = float(model.predict_proba(vect)[0][1])
    fake_percentage = round(fake_probability * 100, 2)
    real_percentage = round(100 - fake_percentage, 2)
    return fake_percentage, real_percentage


def source_api_check(company_url):
    domain = extract_domain(company_url)
    if not domain:
        return {
            "domain": "Not provided",
            "score": 50,
            "status": "Unknown",
            "reason": "No source URL was provided.",
        }

    parts = domain.split(".")
    score = 65
    status = "Moderate"
    reasons = []

    if domain in TRUSTED_DOMAINS:
        score = 15
        status = "Trusted"
        reasons.append("Known job platform domain.")
    else:
        if len(parts) > 3:
            score += 10
            reasons.append("Long or unusual subdomain structure.")
        if any(term in domain for term in ["job", "career", "hiring", "offer"]) and domain not in TRUSTED_DOMAINS:
            score += 5
            reasons.append("Looks like a generic hiring domain.")
        if domain.endswith((".xyz", ".top", ".click", ".shop")):
            score += 15
            reasons.append("Less trusted top-level domain.")

    return {
        "domain": domain,
        "score": min(score, 100),
        "status": status,
        "reason": " ".join(reasons) or "Domain checked with heuristic trust rules.",
    }


def strip_code_fences(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def gemini_risk_assessment(job):
    if not GEMINI_API_KEY:
        return None

    prompt = f"""
You are a fraud-risk analyst for job postings.
Analyze this job posting and return only valid JSON.

Job data:
- title: {normalize_text(job.get("title"))}
- company_name: {normalize_text(job.get("company_name"))}
- company_url: {normalize_text(job.get("company_url"))}
- location: {normalize_text(job.get("location"))}
- description: {normalize_text(job.get("description"))}
- requirements: {normalize_text(job.get("requirements"))}
- benefits: {normalize_text(job.get("benefits"))}

Return JSON with this exact schema:
{{
  "source_score": number,
  "source_status": "Trusted|Moderate|Risky|Unknown",
  "source_reason": "short text",
  "company_score": number,
  "company_status": "Validated|Needs Review|High Risk",
  "company_reason": "short text",
  "risk_score": number,
  "risk_label": "Low Risk|Warning|High Warning",
  "fake_percentage": number,
  "real_percentage": number,
  "suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"]
}}

Rules:
- scores are from 0 to 100
- higher score means higher fake/risk chance
- fake_percentage + real_percentage should equal 100
- keep reasons short and practical
- return JSON only, no markdown
""".strip()

    payload = {
        "contents": [{"parts": [{"text": prompt}]}]
    }

    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=25) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError):
        return None

    try:
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(strip_code_fences(text))
    except (KeyError, IndexError, json.JSONDecodeError, TypeError):
        return None

    return parsed


def company_validation_api(company_name, company_url, job_text):
    company_name = normalize_text(company_name)
    score = 45
    reasons = []
    status = "Needs Review"

    if not company_name:
        score += 25
        reasons.append("Company name is missing.")
    elif company_name.lower() in COMPANY_RED_FLAGS:
        score += 25
        reasons.append("Company name looks hidden or generic.")
    else:
        score -= 15
        reasons.append("Company name was provided.")

    domain = extract_domain(company_url)
    company_slug = re.sub(r"[^a-z0-9]", "", company_name.lower())
    if domain and company_slug:
        domain_slug = re.sub(r"[^a-z0-9]", "", domain.split(".")[0])
        if company_slug and company_slug in domain_slug:
            score -= 10
            reasons.append("Company name matches the URL domain.")

    lowered_text = job_text.lower()
    for term in SUSPICIOUS_TERMS:
        if term in lowered_text:
            score += 6
            reasons.append(f'Suspicious phrase found: "{term}".')

    score = max(0, min(score, 100))
    if score <= 25:
        status = "Validated"
    elif score >= 70:
        status = "High Risk"

    return {
        "score": score,
        "status": status,
        "reason": " ".join(reasons),
    }


def combine_scores(ml_score, source_score, company_score):
    combined = round((ml_score * 0.6) + (source_score * 0.2) + (company_score * 0.2), 2)
    if combined >= 70:
        final_result = "High Warning"
    elif combined >= 40:
        final_result = "Warning"
    else:
        final_result = "Low Risk"
    return combined, final_result


def build_suggestions(final_result, source_check, company_check, ml_score):
    suggestions = []

    if final_result == "High Warning":
        suggestions.append("Do not apply until the company and posting source are verified manually.")
        suggestions.append("Search the company independently on LinkedIn or the official website.")
    elif final_result == "Warning":
        suggestions.append("Treat this posting carefully and verify recruiter identity before sharing details.")
    else:
        suggestions.append("The posting looks safer, but still verify role details before applying.")

    if source_check["score"] >= 60:
        suggestions.append("Check whether the URL belongs to an official company or trusted job platform.")
    if company_check["score"] >= 60:
        suggestions.append("Ask for company website, email domain, and recruiter profile before proceeding.")
    if ml_score >= 60:
        suggestions.append("Review the text for unrealistic salary promises or pressure tactics.")

    if not suggestions:
        suggestions.append("No major warning signs were found from the current checks.")

    return suggestions


def merge_gemini_result(fake_percentage, real_percentage, source_check, company_check, combined_score, prediction, suggestions, gemini_result):
    if not gemini_result:
        return {
            "fake_percentage": fake_percentage,
            "real_percentage": real_percentage,
            "source_check": source_check,
            "company_check": company_check,
            "combined_score": combined_score,
            "prediction": prediction,
            "suggestions": suggestions,
            "used_gemini": False,
        }

    merged_fake = round(float(gemini_result.get("fake_percentage", fake_percentage)), 2)
    merged_real = round(float(gemini_result.get("real_percentage", 100 - merged_fake)), 2)

    merged_source = {
        "score": max(0, min(float(gemini_result.get("source_score", source_check["score"])), 100)),
        "status": gemini_result.get("source_status", source_check["status"]),
        "reason": gemini_result.get("source_reason", source_check["reason"]),
        "domain": source_check["domain"],
    }

    merged_company = {
        "score": max(0, min(float(gemini_result.get("company_score", company_check["score"])), 100)),
        "status": gemini_result.get("company_status", company_check["status"]),
        "reason": gemini_result.get("company_reason", company_check["reason"]),
    }

    merged_combined = round(float(gemini_result.get("risk_score", combined_score)), 2)
    merged_prediction = gemini_result.get("risk_label", prediction)
    merged_suggestions = gemini_result.get("suggestions", suggestions) or suggestions

    return {
        "fake_percentage": merged_fake,
        "real_percentage": merged_real,
        "source_check": merged_source,
        "company_check": merged_company,
        "combined_score": merged_combined,
        "prediction": merged_prediction,
        "suggestions": merged_suggestions,
        "used_gemini": True,
    }


@app.route("/")
def login():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def handle_login():
    username = request.form.get("username")
    password = request.form.get("password")

    if username == "admin" and password == "1234":
        return redirect(url_for("home"))
    return render_template("login.html", error="Invalid Credentials")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        job = get_job_payload(request.form, request.files.get("job_file"))
        job_text = build_model_text(job)

        fake_percentage, real_percentage = analyze_text_score(job_text)
        source_check = source_api_check(job.get("company_url"))
        company_check = company_validation_api(
            job.get("company_name"),
            job.get("company_url"),
            job_text,
        )

        combined_score, prediction = combine_scores(
            fake_percentage,
            source_check["score"],
            company_check["score"],
        )

        suggestions = build_suggestions(prediction, source_check, company_check, fake_percentage)
        gemini_result = gemini_risk_assessment(job)
        merged_result = merge_gemini_result(
            fake_percentage,
            real_percentage,
            source_check,
            company_check,
            combined_score,
            prediction,
            suggestions,
            gemini_result,
        )

        result = {
            "prediction": merged_result["prediction"],
            "combined_score": merged_result["combined_score"],
            "fake_percentage": merged_result["fake_percentage"],
            "real_percentage": merged_result["real_percentage"],
            "ml_score": fake_percentage,
            "source_check": merged_result["source_check"],
            "company_check": merged_result["company_check"],
            "suggestions": merged_result["suggestions"],
            "used_gemini": merged_result["used_gemini"],
            "job": job,
        }
        return render_template("home.html", result=result)
    except ValueError as exc:
        return render_template("home.html", error=str(exc))
    except Exception as exc:
        return render_template("home.html", error=f"Unable to process the job posting: {exc}")


if __name__ == "__main__":
    app.run(debug=True)
