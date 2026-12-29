# Password Strength Classification (AI-ML-085)

End-to-end exploratory data analysis, machine learning classification, and privacy-safe Flask web application built from `data.csv`.

> **Privacy Guarantee:** Actual password values are **never** printed, logged, plotted, or persisted to any output artifact. Raw password strings are discarded immediately after feature extraction. Batch CSV uploads are processed strictly in memory and returned with masked passwords.

## Project Structure

```text
PasswordStrength/
├── data.csv                                            # Input dataset (not committed to VCS)
├── requirements.txt                                    # Pinned runtime dependencies
├── README.md                                           # Project documentation (no personal details)
├── sample_batch.csv                                    # 15 synthetic test passwords for batch audit
├── generate_report.py                                  # Standalone report generator (outside Source_Code/)
├── Report.docx                                         # Project report (outside Source_Code/)
├── screenshots/                                        # Diagrams & live Flask app screenshots
├── venv/                                               # Virtual environment (outside Source_Code/)
└── Source_Code/
    ├── config.py                                       # Paths, encodings, labels, feature definitions
    ├── data_loader.py                                  # Encoding fallback, bad-line counter, cleaning
    ├── features.py                                     # Core 5 + 15 derived structural features
    ├── eda.py                                          # 9 EDA charts + numeric summary tables
    ├── modeling.py                                     # OvR pipelines, 3-fold CV, 5 eval charts, compress=3
    ├── main.py                                         # End-to-end pipeline orchestrator
    ├── predict.py                                      # Masked/stdin CLI predictor (never echoes input)
    ├── app.py                                          # Privacy-safe Flask web app (in-memory only)
    ├── test_app.py                                     # Automated Flask API & privacy tests
    ├── templates/index.html                            # Single-page web UI
    ├── static/styles.css                               # UI stylesheet
    ├── static/app.js                                   # Live prediction & batch audit client logic
    └── outputs/
        ├── feature_dataset_anonymized.csv              # Numeric features only (no passwords)
        ├── summary_report.json                         # Machine-readable audit & metrics
        ├── summary_report.md                           # Human-readable summary report
        ├── eda/                                        # 9 EDA PNG charts
        └── models/                                     # Compressed joblib models, 5 eval charts & reports
```

## Dataset Cleaning & Real Counts

| Metric | Value |
| --- | ---: |
| Encodings Tried (in order) | `utf-8`, `latin-1`, `cp1252` |
| Encoding Used | `utf-8` |
| File Size | 8,713,632 bytes |
| Total Lines (incl. header) | 669,880 |
| Bad Lines Skipped | 239 |
| Rows Parsed | 669,640 |
| Null Rows Dropped | 1 (`password=1`, `strength=0`) |
| Empty Password Rows Dropped | 0 |
| Invalid Label Rows Dropped | 0 |
| Duplicates Dropped | 0 |
| **Final Clean Rows** | **669,639** |

### Class Distribution (`0=Weak`, `1=Medium`, `2=Strong`)

| Class | Count | Share | Length Range in `data.csv` |
| --- | ---: | ---: | --- |
| Weak (0) | 89,701 | 13.40% | `1–7` |
| Medium (1) | 496,801 | 74.19% | `8–13` |
| Strong (2) | 83,137 | 12.42% | `14–220` |

## Modeling Setup & Real Results

- **Split:** Stratified 80/20 (`train=535,711`, `test=133,928`, `random_state=42`, zero index overlap)
- **Features (5):** `length`, `special`, `digit`, `uppercase`, `lowercase`
- **Pipelines:** `StandardScaler` → `OneVsRestClassifier(...)` with `class_weight="balanced"`
  - `RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_split=10, min_samples_leaf=5, class_weight="balanced", random_state=42)`
  - `LogisticRegression(max_iter=300, C=1.0, solver="lbfgs", class_weight="balanced", random_state=42)`
- **Cross-Validation:** 3-fold `StratifiedKFold(shuffle=True, random_state=42)` on training split only
- **Serialization:** `joblib.dump(..., compress=3)`

| Model | Test Acc | Macro P | Macro R | Macro F1 | ROC-AUC (OvR) | 3-Fold CV Macro F1 | Train LL | Test LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RandomForest (OvR)** | 100.00% | 100.00% | 100.00% | 100.00% | 1.000000 | 100.00% ± 0.00% | 0.00037 | 0.00038 |
| **LogisticRegression (OvR)** | 99.70% | 99.25% | 99.87% | 99.56% | 0.998530 | 99.48% ± 0.06% | 0.07064 | 0.06845 |

## Leakage Check & Limitations

- **No train/test leakage:** Raw passwords are dropped before EDA and modeling; `StandardScaler` fits strictly inside each `Pipeline` / CV fold; internal log-loss curves use only `X_train`; zero train/test index overlap.
- **Label-rule limitation:** In the provided `data.csv`, strength labels show **100.0000%** agreement with fixed length thresholds (`<= 7` Weak, `8–13` Medium, `>= 14` Strong), and `special + digit + uppercase + lowercase == length` on `99.9988%` of rows. Consequently, model scores reflect that labeling rule rather than real-world cryptographic resistance against dictionary, pattern, keyboard-walk, or breached-password attacks.
- **Deployment limitation:** The Flask server uses Werkzeug's local development server bound to `127.0.0.1:5085` (for local demonstration only; production deployments should use a WSGI server behind HTTPS).

## Pinned Dependencies

See `requirements.txt` (`numpy==2.4.6`, `pandas==3.1.2`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `flask==3.1.3`).

## Quick Start

```powershell
# Create and activate virtual environment (outside Source_Code/)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt

# Run full pipeline (data loading, 9 EDA charts, OvR training/CV, 5 eval charts)
python Source_Code\main.py

# Or run modeling only from anonymized features
python Source_Code\modeling.py

# Run Flask API & privacy test suite
python Source_Code\test_app.py

# Start the privacy-safe Flask app (default http://127.0.0.1:5085)
python Source_Code\app.py

# Safe CLI predictor (hidden input, never echoed)
python Source_Code\predict.py
```

## Dataset Source

Password Strength Classifier Dataset (Kaggle): https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset
