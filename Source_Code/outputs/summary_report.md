# Password Strength Classification (AI-ML-085) — Summary Report

> **Privacy Notice:** No actual password values are printed, logged, plotted, or saved anywhere in this project.

## 1. Data Loading & Cleaning Summary

| Metric | Value |
| --- | ---: |
| Encoding Used | `utf-8` |
| File Size (bytes) | 8,713,632 |
| Total Lines (incl. header) | 669,880 |
| Bad Lines Skipped | 239 |
| Rows Parsed | 669,640 |
| Null Password Values | 1 |
| Null Strength Values | 0 |
| Null Rows Dropped | 1 |
| Empty Password Rows Dropped | 0 |
| Invalid Label Rows Dropped | 0 |
| Exact Duplicate Rows Dropped | 0 |
| Conflicting Password Rows Dropped | 0 |
| **Final Clean Rows** | **669,639** |

### Class Distribution (0=Weak, 1=Medium, 2=Strong)

| Class | Count | Share (%) |
| --- | ---: | ---: |
| Weak | 89,701 | 13.40% |
| Medium | 496,801 | 74.19% |
| Strong | 83,137 | 12.42% |

## 2. Feature Extraction Overview

- **Core 5 Features:** `length, special, digit, uppercase, lowercase`
- **Total Enriched Features:** 20
- **Length Range:** min=1, median=9, mean=9.99, p95=16, p99=17, max=220
- **Passwords > 30 chars:** 35
- **Passwords containing special chars:** 18,747
- **Passwords containing digits:** 664,227
- **Passwords containing uppercase:** 87,164
- **Passwords containing lowercase:** 657,079
- **Non-ASCII rows:** 344 | **Whitespace rows:** 853 | **Control-char rows:** 29

### Mean Core Feature Values by Class

| Class | Length | Special | Digit | Uppercase | Lowercase | Shannon Entropy | Active Classes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weak | 6.55 | 0.02 | 1.77 | 0.08 | 4.67 | 2.46 | 2.00 |
| Medium | 9.62 | 0.02 | 3.45 | 0.08 | 6.07 | 2.95 | 2.00 |
| Strong | 15.93 | 0.24 | 3.10 | 5.82 | 6.77 | 3.70 | 3.05 |

## 3. Model Comparison (Stratified 80/20 Split, StandardScaler + OneVsRestClassifier, `class_weight="balanced"`)

- Train Rows: **535,711** | Test Rows: **133,928** (`random_state=42`)
- Best Model (saved with `joblib compress=3`): **RandomForest (OvR)**

| Model | Accuracy | Macro P | Macro R | Macro F1 | ROC-AUC (OvR) | 3-Fold CV F1 (Mean ± Std) | Train LL | Test LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest (OvR) | 100.00% | 100.00% | 100.00% | 100.00% | 1.000000 | 100.00% ± 0.00% | 0.00037 | 0.00038 |
| LogisticRegression (OvR) | 99.70% | 99.25% | 99.87% | 99.56% | 0.998530 | 99.48% ± 0.06% | 0.07064 | 0.06845 |

### Best Model Per-Class Metrics (RandomForest (OvR))

| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weak | 100.00% | 100.00% | 100.00% | 1.000000 | 17,940 |
| Medium | 100.00% | 100.00% | 100.00% | 1.000000 | 99,360 |
| Strong | 100.00% | 100.00% | 100.00% | 1.000000 | 16,628 |

### Why Scores Are Near 100%

Near-100% / 100% scores occur because the dataset labels in data.csv are deterministically separated by password length (Weak: 1–7, Medium: 8–13, Strong: 14–220) with exact agreement across clean rows. Furthermore, special + digit + uppercase + lowercase equals length on nearly all rows (any small gap comes from uncased Unicode alphanumeric characters), so even a linear model (LogisticRegression) or shallow trees (RandomForest max_depth=8) recover the exact decision boundaries. This reflects the dataset's labeling rule rather than real-world cryptographic password strength.

## 4. Generated EDA Charts (9 Charts)

- `01_class_distribution.png`
- `02_length_distribution_by_class.png`
- `03_length_boxplot_by_class.png`
- `04_character_counts_by_class.png`
- `05_feature_distributions_grid.png`
- `06_character_composition_stacked.png`
- `07_correlation_heatmap.png`
- `08_length_vs_strength_rate.png`
- `09_entropy_and_diversity_by_class.png`
