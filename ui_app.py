import csv
import sys
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from extract_features import (
    canonicalize_url,
    extract_features,
    get_registered_domain,
)

STATIC_DIR = BASE_DIR / "static"

MODEL_PATHS = [
    BASE_DIR / "models" / "linkguard_gradient_boosting.joblib",
    BASE_DIR / "models" / "linkguard_model_v2.joblib",
    BASE_DIR / "models" / "linkguard_random_forest.joblib",
    BASE_DIR / "models" / "linkguard_model.joblib",
]


def load_model():
    """Load the first available trained LinkGuard model."""
    for path in MODEL_PATHS:
        if path.is_file():
            return joblib.load(path), path
    raise RuntimeError(
        "No trained model found in models/. Run 'python train_gradient_boosting.py' first."
    )


def load_model_comparison() -> list[dict]:
    """Read model comparison metrics from CSV if present."""
    csv_path = BASE_DIR / "models" / "model_comparison.csv"
    if not csv_path.is_file():
        return []
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
    return rows


model, chosen_path = load_model()

app = FastAPI(
    title="SUS Link Detector Web UI",
    version="1.0.0",
    description="Python-powered interactive UI for SUS Link Detector URL threat classification.",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)


class BatchAnalyzeRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=50)


def validate_url(raw_url: str) -> str:
    """Validate and normalize an input URL string."""
    url = raw_url.strip()
    if not url:
        raise ValueError("URL cannot be empty.")

    if len(url) > 4096:
        raise ValueError("URL exceeds maximum length of 4096 characters.")

    candidate = url if "://" in url else "https://" + url

    try:
        parsed = urlsplit(candidate)
        _ = parsed.port
    except ValueError:
        raise ValueError("Malformed URL or invalid port.")

    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if not parsed.hostname or any(ch.isspace() for ch in url):
        raise ValueError("Invalid URL or missing hostname.")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing embedded credentials are not supported.")

    return url


def run_prediction(raw_url: str) -> dict:
    """Extract features and run LinkGuard ML classification for a single URL."""
    original_url = validate_url(raw_url)
    canonical = canonicalize_url(original_url)
    features = extract_features(original_url)
    features_df = pd.DataFrame([features])

    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
        missing = set(expected_features) - set(features_df.columns)
        if missing:
            raise RuntimeError(
                "Feature extraction is missing trained features: "
                + ", ".join(sorted(missing))
            )
        features_df = features_df[expected_features]

    prediction = str(model.predict(features_df)[0])
    probabilities = model.predict_proba(features_df)[0]
    classes = [str(label) for label in model.classes_]

    sorted_probs = sorted(
        (
            {"label": label, "probability": round(float(prob) * 100, 2)}
            for label, prob in zip(classes, probabilities)
        ),
        key=lambda item: item["probability"],
        reverse=True,
    )

    confidence = round(float(max(probabilities)) * 100, 2)
    host = urlsplit("//" + canonical).hostname or ""
    registered_domain = get_registered_domain(host)
    brand_impersonation = bool(features.get("brand_impersonation", 0))

    effective_verdict = prediction
    if brand_impersonation and prediction.lower() == "benign":
        effective_verdict = "suspicious"

    verdict_lower = effective_verdict.lower()
    if verdict_lower == "benign":
        risk_level = "LOW"
        recommendation = (
            "The model classified this URL as benign. "
            "This matches standard web traffic patterns, though it is not a guarantee of safety."
        )
    elif verdict_lower == "suspicious":
        risk_level = "MEDIUM"
        recommendation = (
            "Potential brand impersonation detected. A recognized brand name appears "
            "in an unrelated domain or subdomain. Do not enter credentials without verifying."
        )
    elif verdict_lower == "phishing":
        risk_level = "HIGH"
        recommendation = (
            "Phishing patterns detected. Avoid entering passwords, payment details, "
            "or personal information on this link."
        )
    elif verdict_lower == "malware":
        risk_level = "HIGH"
        recommendation = (
            "Malware risk detected. Do not download files or execute scripts from this URL."
        )
    elif verdict_lower == "defacement":
        risk_level = "HIGH"
        recommendation = (
            "Defacement or compromised server patterns detected. Treat this destination with caution."
        )
    else:
        risk_level = "MEDIUM"
        recommendation = "Review domain details and verify with independent security tools."

    return {
        "url": original_url,
        "canonicalUrl": canonical,
        "host": host,
        "registeredDomain": registered_domain,
        "modelFile": chosen_path.name,
        "modelPrediction": prediction,
        "verdict": effective_verdict.upper(),
        "riskLevel": risk_level,
        "confidence": confidence,
        "probabilities": sorted_probs,
        "signals": {
            "isKnownTopDomain": bool(features.get("is_known_top_domain", 0)),
            "brandImpersonation": brand_impersonation,
            "hasIpAddress": bool(features.get("has_ip", 0)),
            "suspiciousTld": bool(features.get("suspicious_tld", 0)),
            "isShortener": bool(features.get("is_shortener", 0)),
            "hasPort": bool(features.get("has_port", 0)),
            "suspiciousKeywordCount": int(features.get("suspicious_keyword_count", 0)),
        },
        "features": features,
        "recommendation": recommendation,
        "limitations": [
            "ML classification is probabilistic and does not guarantee safety or maliciousness.",
            "Dynamic redirects and page contents are not fetched or executed.",
            "Combine results with independent threat-intelligence sources for critical decisions.",
        ],
    }


@app.get("/")
def serve_ui():
    """Serve the main LinkGuard web interface."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="UI template not found.")
    return FileResponse(str(index_file), headers={"Cache-Control": "no-store"})


@app.get("/api/info")
def api_info():
    """Return active model metadata and comparison benchmarks."""
    return {
        "status": "healthy",
        "modelFile": chosen_path.name,
        "classes": [str(c) for c in model.classes_],
        "featureCount": len(getattr(model, "feature_names_in_", [])) or 29,
        "comparison": load_model_comparison(),
    }


@app.post("/api/analyze")
def analyze_single(request: AnalyzeRequest):
    """Analyze a single URL and return detailed prediction and feature breakdown."""
    try:
        return run_prediction(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to analyze URL. Check server logs for details.",
        )


@app.post("/api/analyze-batch")
def analyze_batch(request: BatchAnalyzeRequest):
    """Analyze up to 50 URLs in a single request."""
    results = []
    summary = {"total": 0, "low": 0, "medium": 0, "high": 0, "errors": 0}

    for raw in request.urls:
        cleaned = raw.strip()
        if not cleaned:
            continue
        summary["total"] += 1
        try:
            res = run_prediction(cleaned)
            risk = res["riskLevel"].lower()
            if risk in summary:
                summary[risk] += 1
            results.append({"ok": True, "result": res})
        except ValueError as exc:
            summary["errors"] += 1
            results.append({"ok": False, "url": cleaned, "error": str(exc)})
        except Exception:
            summary["errors"] += 1
            results.append({"ok": False, "url": cleaned, "error": "Analysis failed."})

    if summary["total"] == 0:
        raise HTTPException(status_code=400, detail="No valid non-empty URLs provided.")

    return {"summary": summary, "items": results}


if __name__ == "__main__":
    print("=" * 56)
    print("  SUS Link Detector Web UI")
    print(f"  Model: {chosen_path.name}")
    print("  Open in browser: http://127.0.0.1:8000")
    print("=" * 56)
    uvicorn.run("ui_app:app", host="127.0.0.1", port=8000, reload=False)
