# SUS Link Detector

**Live Web App:** https://suslinkdetectormodel.vercel.app/

SUS Link Detector is a machine learning web application that inspects URLs and classifies them into threat categories (`benign`, `phishing`, `malware`, or `defacement`) using structural, lexical, and domain-intelligence features without fetching external page content.

---

## Web Interface Features

- **Single URL Inspector**:
  - Analyzes any HTTP/HTTPS URL (or bare domain) and returns a verdict (`BENIGN`, `SUSPICIOUS`, `PHISHING`, `MALWARE`, or `DEFACEMENT`) with a `LOW`, `MEDIUM`, or `HIGH` risk level and confidence score.
  - Displays probability bars across all 4 target classes.
  - Breaks down canonical URL, hostname, and registered domain (`eTLD+1`).
  - Highlights deterministic security signals (verified major domain, brand impersonation, raw IP host, high-abuse TLD, URL shortener, and sensitive keywords).
  - Lets users expand and inspect all **29 extracted ML features**.
  - Keeps a clickable **Recent Session Scans** list.
- **Batch URL Scanner**:
  - Scans up to **50 URLs** at once (one per line).
  - Shows a summary count strip (Total, Low Risk, Medium Risk, High Risk, Invalid/Errors) and a results table with one-click drill-down and **CSV export**.
- **Model & Methodology**:
  - Displays the active model file, supported classes, feature count, and recorded evaluation benchmarks.

---

## Model & Feature Pipeline

- **Active Model:** `models/linkguard_gradient_boosting.joblib`
- **Target Classes:** `benign`, `defacement`, `malware`, `phishing`
- **Feature Extractor:** `extract_features.py` (29 features including URL/hostname/path/query lengths, dot/hyphen/underscore/slash/digit counts and ratios, Shannon entropy of hostname and URL, IP address detection, port presence, subdomain depth, shortener detection, high-abuse TLD check, sensitive keyword count, brand impersonation check, and vowel/consonant ratios).

### Recorded Model Metrics (`models/model_comparison.csv`)

| Model | Accuracy (%) | Macro F1 (%) | Phishing Recall (%) |
| --- | --- | --- | --- |
| Gradient Boosting | 84.54 | 79.0 | 38.29 |

---

## Project Structure

- `ui_app.py`: FastAPI web server serving the UI and analysis endpoints (`/`, `/api/info`, `/api/analyze`, `/api/analyze-batch`).
- `static/index.html`: Responsive, accessible frontend interface.
- `extract_features.py`: URL canonicalization (`canonicalize_url`), registered domain parsing (`get_registered_domain`), and 29-feature extraction (`extract_features`).
- `main.py`: Optional standalone REST API with `x-api-key` authentication (`POST /predict`, `GET /health`).
- `predict_linkguard.py` / `predict_url.py`: Command-line inspection scripts.
- `models/linkguard_gradient_boosting.joblib`: Trained scikit-learn Gradient Boosting model.
- `vercel.json` & `.vercelignore`: Vercel deployment configuration.

---

## Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/NISS007-TECH/SUS_Link_Detector_ML_Model.git
   cd SUS_Link_Detector_ML_Model
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. Start the web UI:
   ```bash
   python ui_app.py
   ```

4. Open `http://127.0.0.1:8000` in your browser.

---

## Limitations

- Machine learning predictions are probabilistic and do not guarantee that a URL is safe or malicious.
- The detector analyzes URL structure and domain heuristics only; it does not fetch or execute destination web pages.
- For critical security decisions, combine results with independent threat-intelligence sources.
