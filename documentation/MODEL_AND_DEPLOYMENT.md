# Machine Learning Pipeline & Deployment Documentation

This document details **Section 8** of [Outlier_outlaws.ipynb](../Outlier_outlaws.ipynb) and **Section 10** of [submissions/Outlier_Outlaws_report.pdf](../submissions/Outlier_Outlaws_report.pdf), covering target formulation, preprocessing, hyperparameter tuning, test evaluation, production architecture, and critical review.

---

## 1. Problem Formulation & Data Partitioning

- **Target Variable:** `is_fake = 1 - is_kept`
  - `is_fake = 1` indicates an unfulfilled/fake Promise to Pay (the business target of interest).
  - `is_fake = 0` indicates a kept promise ($\ge 80\%$ of target amount paid within `[captured_ts, promised_date + 3d]`).
- **Time-Aware Account Splits (`splits.csv`):**
  - **Train:** `2,572` PTPs (`1,841` fake / `731` kept) — used exclusively for imputation, scaling, TF-IDF fitting, 3-fold CV, and hyperparameter tuning.
  - **Validation:** `561` PTPs (`422` fake / `139` kept) — used exclusively for decision threshold selection maximizing F1-Score.
  - **Test:** `563` PTPs (`402` fake / `161` kept) — touched once for final out-of-sample evaluation (`71.40%` fake base rate).

---

## 2. Feature Groups & Preprocessing Pipeline

Full call transcripts are reconstructed per `call_id` as speaker-prefixed text (`"<speaker>: <text>"`), mapped to `ptp_id` via `dial_attempts.csv`, and joined into `final_features_df` as `full_text` (empty string `""` if no transcript exists).

A single scikit-learn `ColumnTransformer` processes **23 input columns** (22 structured + 1 text) strictly inside each cross-validation fold and inference call (`remainder='drop'`):

| Transformer Branch | Features | Count | Pipeline Operations |
| :--- | :--- | :---: | :--- |
| **`num`** | `seconds_to_hangup`, `salary_proximity_score`, `historical_keep_rate`, `hardship_score`, `composite_hardship_index` | 5 | `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()` |
| **`cat`** | `language_team_encoded`, `shift_bunching_flag`, `has_hedge`, `has_condition`, `has_vague`, `has_firm`, `category_A_uncertainty`, `category_B_conditional`, `borrower_proposed_date`, `agent_proposed_date`, `is_high_risk_repeat_promiser`, plus 6 `lender_*` one-hot columns | 17 | `SimpleImputer(strategy='most_frequent')` |
| **`tfidf`** | `full_text` | 1 | `TfidfVectorizer(max_features=1000, ngram_range=(1, 2))` |

> Note: For **Gaussian Naive Bayes**, which requires dense input arrays, the pipeline inserts `FunctionTransformer(lambda x: x.toarray(), accept_sparse=True)` between `preprocessor` and `clf`.

---

## 3. Training, Hyperparameter Search & Threshold Tuning

### 3.1 Optimization Protocol

All six models share an identical evaluation wrapper (`grid_search_and_evaluate`):
1. **Cross-Validation:** 3-fold `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`.
2. **Scoring Metric (`GridSearchCV`):** `average_precision` (**PR-AUC**), measuring ranking quality across all thresholds without being inflated by true negatives.
3. **Threshold Calibration:** Using `precision_recall_curve` on `X_val` probabilities, select the threshold maximizing validation **F1-Score** (`2 * P * R / (P + R + 1e-10)`).
4. **Test Evaluation:** Apply the best estimator and selected threshold once on `X_test`, reporting PR-AUC, F1, Precision, and Recall.

### 3.2 Search Space & Selected Parameters (34 Combos × 3 Folds)

| Model | Grid Search Space | Combos | Best Parameters |
| :--- | :--- | :---: | :--- |
| **Logistic Regression** | `C`: `[0.1, 1.0, 10.0]` (`max_iter=1000`, `class_weight='balanced'`) | 3 | `C=1.0` |
| **Decision Tree** | `max_depth`: `[3, 5, None]`, `min_samples_split`: `[2, 10]` (`class_weight='balanced'`) | 6 | `max_depth=3`, `min_samples_split=2` |
| **Random Forest** | `n_estimators`: `[100, 200]`, `max_depth`: `[5, 10, None]` (`class_weight='balanced'`) | 6 | `n_estimators=200`, `max_depth=10` |
| **Gaussian Naive Bayes** | `var_smoothing`: `[1e-9, 1e-8, 1e-7]` | 3 | `var_smoothing=1e-7` |
| **Gradient Boosting** | `n_estimators`: `[100, 200]`, `max_depth`: `[3, 4]` | 4 | `n_estimators=100`, `max_depth=3` |
| **XGBoost (Final)** | `n_estimators`: `[200, 400]`, `max_depth`: `[3, 4, 5]`, `learning_rate`: `[0.03, 0.05]`, `subsample=0.8`, `colsample_bytree=0.8` (`eval_metric='aucpr'`, `scale_pos_weight=neg/pos`) | 12 | `n_estimators=200`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8` |

---

## 4. Test Set Results & Model Selection

| Model | PR-AUC | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8262 | 0.8421 | 0.7299 | 0.9950 |
| **Decision Tree** | 0.7685 | 0.8332 | 0.7140 | 1.0000 |
| **Random Forest** | 0.8278 | 0.8426 | 0.7361 | 0.9851 |
| **Gaussian Naive Bayes** | 0.8231 | 0.8363 | 0.7199 | 0.9975 |
| **Gradient Boosting** | 0.8336 | 0.8447 | 0.7379 | 0.9876 |
| **XGBoost (Selected)** | **0.8341** | **0.8458** | **0.7425** | **0.9826** |

![Test Set Precision-Recall Curves](../images/img15.png)

**Why XGBoost Won:** XGBoost achieved the highest **PR-AUC (`0.8341`)**, **F1-Score (`0.8458`)**, and **Precision (`0.7425`)** while catching **`98.26%`** of fake promises. Its shallow tree depth (`3`) paired with a low learning rate (`0.03`) and subsampling (`0.8`) keeps variance low on 2,572 training rows.

---

## 5. Production Integration & Inference Guide

### 5.1 Two-Stage Operational Workflow

1. **Stage 1 — Real-Time Call Scoring:** At PTP capture, ingest borrower financial history, shift/agent metadata, lexical flags, and `full_text` transcript into `outputs/fake_ptp_xgboost_pipeline.pkl`.
   - High fake-risk predictions trigger compliant in-call prompts (e.g., asking for a small UPI part-payment now or shifting the date closer to `salary_credit_day`) and prevent long account parking.
   - Cases showing high `composite_hardship_index` are routed gently (restructuring / human review) to stay compliant with the **RBI Fair Practices Code**.
2. **Stage 2 — 24-Hour Digital Re-Scoring:** Update promise credibility using `digital_intent_index_24h` (`payment_link_opened`, SMS `YES/NO`, inbound callbacks) to shorten or extend follow-up cadences dynamically.

### 5.2 Loading & Running the Saved Pipeline

```python
import joblib
import pandas as pd

model = joblib.load("outputs/fake_ptp_xgboost_pipeline.pkl")

required_cols = [
    "seconds_to_hangup", "salary_proximity_score", "historical_keep_rate",
    "hardship_score", "composite_hardship_index",
    "language_team_encoded", "shift_bunching_flag", "has_hedge", "has_condition",
    "has_vague", "has_firm", "category_A_uncertainty", "category_B_conditional",
    "borrower_proposed_date", "agent_proposed_date", "is_high_risk_repeat_promiser",
    "lender_Fintech NBFC", "lender_NBFC", "lender_NBFC (MSME)",
    "lender_NBFC-MFI", "lender_Private bank", "lender_Small finance bank",
    "full_text",
]

# Probability of fake PTP (is_fake = 1)
probs_fake = model.predict_proba(df[required_cols])[:, 1]

# Note: Decision threshold is NOT bundled inside the .pkl file.
# Apply a cost-calibrated or validation-tuned threshold tau:
preds_fake = (probs_fake >= tau).astype(int)
```

---

## 6. Critical Methodological Review & Caveats

1. **Majority-Class Positive Baseline (`71.4%` Test Base Rate):** Since broken PTPs form ~72% of the data, flagging every call achieves Recall = `1.000`, Precision = `0.714`, and F1 = `0.833` (matching the Decision Tree row). Thus XGBoost's `0.8341` PR-AUC vs. `0.714` baseline represents moderate, real ranking lift rather than a massive margin—and top-5 models sit within `~0.01` PR-AUC of each other.
2. **Threshold Selection Beyond Max-F1:** Selecting `best_threshold` via max validation F1 drives test recall to `~98–100%` across models. In production, the threshold should optimize **net recovery cost** or report **precision at a fixed business recall / top-k capacity**.
3. **`scale_pos_weight` Setting:** `neg / pos` (`731 / 1841 ≈ 0.397`) weights down `is_fake = 1` because fake PTPs are the majority class; removing or inverting this weight to match business misclassification costs (False Positives vs. False Negatives) should be benchmarked.
4. **Additional Technical Enhancements:** Switch `language_team_encoded` from unsmoothed mean encoding to m-estimate/Bayesian smoothing, serialize the chosen decision threshold alongside metadata in the deployment artifact, incorporate audio prosody signals where DPDP-compliant, and run a randomized controlled trial (RCT) before full rollout.
