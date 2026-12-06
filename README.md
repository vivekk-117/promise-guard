# Real-Time Fake Promise-to-Pay (PTP) Detection

**Team Outlier Outlaws** · **Open IIT Data Analytics 2026** · **CreditNirvana — Problem Statement 1**

An end-to-end, leakage-free data analytics and machine learning pipeline designed to detect unreliable ("fake") Promises to Pay (PTPs) at capture time in debt collection workflows, complemented by a 24-hour post-call digital engagement re-scoring stage.

---

## Table of Contents

- [Team Outlier Outlaws](#team-outlier-outlaws)
- [Executive Summary](#executive-summary)
- [Problem Context & Constraints](#problem-context--constraints)
- [Repository Structure](#repository-structure)
- [Pipeline Architecture](#pipeline-architecture)
- [Key Analytical Findings](#key-analytical-findings)
- [Model Performance & Comparison](#model-performance--comparison)
- [Getting Started](#getting-started)
- [Limitations & Future Work](#limitations--future-work)
- [Documentation Index](#documentation-index)

---

## Team Outlier Outlaws

| Member | Team | Event |
| :--- | :--- | :--- |
| **Vivek Kumar** | Outlier Outlaws | Open IIT Data Analytics 2026 |
| **Souravi Gupta** | Outlier Outlaws | Open IIT Data Analytics 2026 |
| **Kinshuk Biswas** | Outlier Outlaws | Open IIT Data Analytics 2026 |
| **Subhojeet Ghosh** | Outlier Outlaws | Open IIT Data Analytics 2026 |
| **Ridhima Chitlangia** | Outlier Outlaws | Open IIT Data Analytics 2026 |
| **Riya Mahesh Kondawar** | Outlier Outlaws | Open IIT Data Analytics 2026 |

---

## Executive Summary

More than half of recorded Promises to Pay (PTPs) in debt collections never convert into payments—in our unified dataset of **3,696 PTPs**, **72.1%** (`2,665`) went unfulfilled and only **27.9%** (`1,031`) were kept. Broken promises tie up delinquent accounts in fixed "parking windows," waste days of collections capacity, push recovery into costlier channels (field visits at ₹150–400 vs. bots/tele-calling at ₹1–30), and inflate agent productivity metrics.

Following a strict **validate-before-engineering** principle, we unified 10 relational datasets into a single PTP-level analytical matrix, derived an objective payment-based target (`is_kept` / `is_fake`), validated candidate behavioral, linguistic, and financial signals strictly on the training split, and trained six tuned classification pipelines evaluated on a held-out test set.

| Key Highlight | Verified Result |
| :--- | :--- |
| **Objective Ground Truth (`is_kept`)** | **27.9% Kept** / **72.1% Not Kept (`is_fake = 1`)** across 3,696 PTPs (≥80% paid within `[captured_ts, promised_date + 3d]`) |
| **Label Agreement (Human QA vs. Payments)** | Cramér's $V = 0.5557$, $\chi^2 = 42.93$ ($p < 0.0001$); `escape` & `repeat_promiser` kept **0.0%** vs. `genuine_feasible` kept **57.9%** |
| **Strongest Capture-Time Language Cue** | **Firm commitment** phrases: **45.9%** keep rate vs. **23.1%** without (**+22.8 pp**, $p < 0.0001$) |
| **Strongest Overall Behavioral Signal (Post-Call)** | **24h Digital Intent Index**: fulfillment rises from **14.6%** (index `-1`) to **53.9%** (index `2`) ($\chi^2 = 141.90, p = 1.1 \times 10^{-29}$) |
| **Best Capture-Time Model (XGBoost, Test Set)** | **PR-AUC:** `0.8341` · **F1-Score:** `0.8458` · **Precision:** `0.7425` · **Recall:** `0.9826` |

---

## Problem Context & Constraints

CreditNirvana operates an AI-native collections platform across retail, MSME, and microfinance portfolios (`X`, `1–30`, `31–60`, `61–90`, `90+ / NPA`) with steep channel cost asymmetry (SMS/WhatsApp < ₹1, AI Voice Bot ₹1–3, Tele-caller ₹15–30, Field Visit ₹150–400).

A useful Fake-PTP detector must distinguish six behavioral promise archetypes while respecting three operational constraints:

- **Six PTP Archetypes:** `genuine_feasible`, `genuine_infeasible` (cash-flow mismatch), `escape` (says yes to end call), `third_party` (relative/employee promises), `repeat_promiser` (chronic default history), and `agent_recorded_or_pushed` (integrity failure).
- **Regulatory Compliance:** Adherence to the **RBI Fair Practices Code** (non-coercive tone, no harsher escalation for genuine financial hardship) and India's **DPDP Act** (explainability, auditability, consent & retention limits).
- **Counterfactual & Calibration Constraints:** Historical actions reflect incumbent policies; scores must stay hard for agents/bots to game and avoid unfairly penalizing vulnerable borrowers.

---

## Repository Structure

```text
.
├── README.md                                  # Project overview, results & quickstart (this file)
├── requirements.txt                           # Python dependencies for EDA and modeling
├── .gitignore                                 # Standard Python & Jupyter ignore rules
├── Outlier_outlaws.ipynb                      # Executable end-to-end EDA, feature engineering & ML notebook
├── submissions/                               # Official competition submissions (Open IIT Data Analytics 2026)
│   ├── Outlier_Outlaws_report.pdf             # Submitted 24-page technical solution report
│   └── Outlier_Outlaws_ppt.pptx               # Submitted 9-slide pitch presentation deck
├── documentation/                             # GitHub documentation & problem specification
│   ├── CN_Problem_Statements_v1.docx.pdf      # CreditNirvana competition problem statement brief
│   ├── EDA_AND_FEATURE_ENGINEERING.md         # Schema, statistical tests, findings & 31-col feature dictionary
│   ├── MODEL_AND_DEPLOYMENT.md                # ML pipeline, GridSearchCV tuning, metrics & inference guide
│   └── PITCH_AND_REPORT_ANALYSIS.md           # Summary & cross-artifact review of submitted report + PPT
├── data/
│   ├── ps1_fake_ptp/                          # PS1 tables: ptps, call_transcripts, post_call_events, annotated_ptp_sample
│   ├── shared/                                # Shared platform tables: accounts, dial_attempts, agents, lenders, payments, splits
│   ├── ps2_right_party_contact/               # Sibling competition problem data (not used in PS1)
│   └── ps3_geocoder/                          # Sibling competition problem data (not used in PS1)
├── images/                                    # 15 high-resolution (300 DPI) plots exported from the notebook
│   └── img1.png ... img15.png
└── outputs/
    ├── granular_unified_features.csv          # Exported 3,696 × 31 engineered feature matrix
    └── fake_ptp_xgboost_pipeline.pkl          # Serialized tuned ColumnTransformer + XGBoost pipeline
```

---

## Pipeline Architecture

Every statistic, encoding, and threshold was fitted strictly on the **training split (`2,572` PTPs)**, tuned on **validation (`561` PTPs)**, and evaluated once on **test (`563` PTPs)**.

```mermaid
flowchart LR
    A["10 Raw CSV Sources<br/>(3,696 PTPs · 51,105 Dials · 39,194 Turns)"] --> B["Unification & Target<br/>(is_kept: >=80% paid by +3d)"]
    B --> C["Train-Only Statistical EDA<br/>(Chi-Sq · Kruskal-Wallis · Wilson CIs)"]
    C --> D["Capture-Time Features<br/>(NLP Hedges/TF-IDF · History · Payday · Shift)"]
    D --> E["Stage 1: Real-Time Scoring<br/>(ColumnTransformer + Tuned XGBoost)"]
    C --> F["24h Post-Call Events<br/>(Link Opens · SMS Replies · Inbound Calls)"]
    F --> G["Stage 2: 24h Re-Scoring<br/>(Digital Intent Index Check)"]
```

### Two-Stage Scoring Design
1. **Stage 1 (Capture Time):** Uses only information available up to promise capture—agent/shift dynamics, multilingual transcript cues (English, Hinglish, Kanglish + Devanagari normalization) + TF-IDF bigrams, repayment history, salary proximity, hardship index, and lender controls—to predict `is_fake = 1 - is_kept` cleanly without future leakage.
2. **Stage 2 (24-Hour Follow-Up):** Incorporates `digital_intent_index_24h` (`link_opened + yes_reply + inbound_call - no_reply`) to dynamically adjust parking windows and follow-up priority after capture.

---

## Key Analytical Findings

1. **Payment Ground Truth Validates Human Audit:**  
   Among the 139 annotated training PTPs, human labels strongly align with real payment outcomes ($\chi^2 = 42.93$, Cramér's $V = 0.5557$, $p < 0.0001$). Both `escape` and `repeat_promiser` promises were kept **0.0%** of the time (`agent_recorded_or_pushed`: **10.0%**, `genuine_infeasible`: **11.8%**), compared to **57.9%** for `genuine_feasible`.

   ![PTP Keep Rate by Annotated Type](images/img7.png)

2. **Multilingual Conversational Signals Matter (12.62% Code-Mixed):**  
   In a train audit of 10,927 borrower turns, **12.62%** mixed Hindi/Kannada and English tokens. After Devanagari normalization, lexicon flags revealed sharp keep-rate divergence:
   - **Strong Commitment** (`pakka`, `definitely`, `upi se kar dunga`): **45.9%** kept vs. **23.1%** absent (**+22.8 pp**, $p < 0.0001$).
   - **Vague Timing** (`next week`, `agle hafte`, `month end`): **23.4%** kept vs. **30.5%** absent (**−7.1 pp**, $p = 0.0003$).
   - **Pure Uncertainty** (`dekhta hoon`, `let me see`, `pata nahi`): **17.5%** kept vs. **29.5%** neutral baseline.

   ![Linguistic Cues vs PTP Keep Rate](images/img10.png)

3. **Financial Timing & Habitual Promising:**  
   - Borrowers with $\ge 2$ past PTPs cluster visibly around 0%, ~55%, and 100% historical keep rates; flagging accounts with $\ge 2$ past PTPs and `0.0` keep rate isolates `297` chronic repeat promisers.
   - `genuine_feasible` promises fall a median of **2 days** from the borrower's salary credit date versus **9 days** for `genuine_infeasible` promises (`1,162` non-null accounts).

   ![Distance to Salary Day: Feasible vs Infeasible](images/img13.png)

4. **Post-Call Digital Intent (24h Window):**  
   Within 24 hours of capture (`5,541` events across `2,944` PTPs), opening a payment link nearly doubles fulfillment (**42.7%** vs. **23.4%**), and replying `YES` lifts it to **44.6%**. The composite `digital_intent_index_24h` monotonically separates fulfillment from **14.6%** (index `-1`) to **53.9%** (index `2`).

   ![Fulfillment Rate vs Digital Intent Index and Touchpoint Count](images/img14.png)

---

## Model Performance & Comparison

All six classifiers share an identical `ColumnTransformer` (`5` scaled numeric features, `17` imputed flags/encodings/lender dummies, `1,000`-feature unigram/bigram TF-IDF on `full_text`), tuned via **3-fold Stratified `GridSearchCV`** optimizing `average_precision` (**PR-AUC**), with probability thresholds selected on the validation set to maximize **F1-Score** for `is_fake = 1`.

| Model | Best Tuned Hyperparameters | PR-AUC | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `C=1.0`, `class_weight='balanced'` | 0.8262 | 0.8421 | 0.7299 | 0.9950 |
| **Decision Tree** | `max_depth=3`, `min_samples_split=2`, `class_weight='balanced'` | 0.7685 | 0.8332 | 0.7140 | 1.0000 |
| **Random Forest** | `n_estimators=200`, `max_depth=10`, `class_weight='balanced'` | 0.8278 | 0.8426 | 0.7361 | 0.9851 |
| **Gaussian Naive Bayes** | `var_smoothing=1e-7` (with sparse-to-dense transform) | 0.8231 | 0.8363 | 0.7199 | 0.9975 |
| **Gradient Boosting** | `n_estimators=100`, `max_depth=3` | 0.8336 | 0.8447 | 0.7379 | 0.9876 |
| **XGBoost (Selected)** | `n_estimators=200`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8` | **0.8341** | **0.8458** | **0.7425** | **0.9826** |

![Precision-Recall Curves on Test Set](images/img15.png)

---

## Getting Started

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Notebook Pipeline

Open and execute [Outlier_outlaws.ipynb](Outlier_outlaws.ipynb) sequentially from top to bottom. Execution reproduces:
- All statistical tests and assertions on `train`
- All 15 high-resolution figures in `images/`
- The unified feature matrix at `outputs/granular_unified_features.csv`
- The serialized model pipeline at `outputs/fake_ptp_xgboost_pipeline.pkl`

### 3. Batch Inference with the Exported Model

```python
import joblib
import pandas as pd

# Load serialized ColumnTransformer + XGBoost pipeline
pipeline = joblib.load("outputs/fake_ptp_xgboost_pipeline.pkl")

# Predict probability that a PTP will be FAKE (is_fake = 1)
# Requires the 22 structured columns + 'full_text' speaker-tagged transcript string
fake_probs = pipeline.predict_proba(input_df)[:, 1]
```

> **Note:** `outputs/fake_ptp_xgboost_pipeline.pkl` stores the preprocessing and classifier estimator, not the decision threshold. Apply your validation-tuned or cost-calibrated probability threshold separately before mapping `fake_probs` to binary actions.

---

## Limitations & Future Work

As documented in Section 12 of [submissions/Outlier_Outlaws_report.pdf](submissions/Outlier_Outlaws_report.pdf) and Slide 8 of [submissions/Outlier_Outlaws_ppt.pptx](submissions/Outlier_Outlaws_ppt.pptx):

1. **High Fake-PTP Base Rate (~72%):** Because `is_fake = 1` is the majority class (`0.714` on test), a trivial flag-all rule achieves ~`0.833` F1 (`Decision Tree` recall `1.00`, precision `0.714`). XGBoost's `0.8341` PR-AUC demonstrates real ranking signal above baseline, but evaluating lift/precision at targeted recall levels is more informative than raw F1.
2. **Cost-Sensitive Thresholding:** Maximizing F1 pushes recall to `98.3%`. Production deployment should calibrate thresholds using business cost asymmetry (cost of lost parking days vs. cost of disturbing genuine/hardship borrowers under RBI guidelines).
3. **`scale_pos_weight` Direction:** In training, `scale_pos_weight = neg / pos` ($\approx 0.40 < 1$) slightly down-weighted the majority `is_fake = 1` class; evaluating unweighted or cost-weighted penalties alongside calibrated probabilities is recommended.
4. **Prospective Validation:** Offline models cannot capture closed-loop agent prompt interventions or counterfactual actions; a live randomized trial (A/B test) and separate Stage 2 validation on the 24h digital score are planned next steps.

---

## Documentation Index

| Document | Description |
| :--- | :--- |
| [**`documentation/CN_Problem_Statements_v1.docx.pdf`**](documentation/CN_Problem_Statements_v1.docx.pdf) | Official CreditNirvana competition problem statement brief (PS1, PS2, PS3) |
| [**`documentation/EDA_AND_FEATURE_ENGINEERING.md`**](documentation/EDA_AND_FEATURE_ENGINEERING.md) | Detailed walkthrough of the 10 datasets, statistical tests, findings, figure catalog, and 31-column feature dictionary |
| [**`documentation/MODEL_AND_DEPLOYMENT.md`**](documentation/MODEL_AND_DEPLOYMENT.md) | Preprocessing pipeline, GridSearchCV parameter grids, PR-AUC/F1 justification, inference guide & limitations |
| [**`documentation/PITCH_AND_REPORT_ANALYSIS.md`**](documentation/PITCH_AND_REPORT_ANALYSIS.md) | Summary & cross-artifact review of our submitted report and pitch deck |
| [**`Outlier_outlaws.ipynb`**](Outlier_outlaws.ipynb) | Complete, modularized Jupyter notebook containing all executable code |
| [**`submissions/Outlier_Outlaws_report.pdf`**](submissions/Outlier_Outlaws_report.pdf) | Competition submission: 24-page formal technical report with full tables and figures |
| [**`submissions/Outlier_Outlaws_ppt.pptx`**](submissions/Outlier_Outlaws_ppt.pptx) | Competition submission: 9-slide executive pitch presentation |
