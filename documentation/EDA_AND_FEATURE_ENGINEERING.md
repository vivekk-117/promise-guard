# Exploratory Data Analysis & Feature Engineering Documentation

This document details Stages **0 through 7** of [Outlier_outlaws.ipynb](../Outlier_outlaws.ipynb) and Sections **2 through 9** of [submissions/Outlier_Outlaws_report.pdf](../submissions/Outlier_Outlaws_report.pdf), covering raw data unification, ground-truth label construction, statistical hypothesis testing, engineered features, and exported artifacts.

---

## 1. Data Ingestion & Master Table Unification

### 1.1 Source Files (10 Relational Tables)

Only datasets relevant to **Problem Statement 1 (Fake PTP Detection)** and shared operational entities are loaded (tables under `data/ps2_right_party_contact/` and `data/ps3_geocoder/` are excluded).

| File | Rows | Columns | Analytical Role |
| :--- | :---: | :---: | :--- |
| `data/ps1_fake_ptp/ptps.csv` | 3,696 | 13 | Primary unit of analysis (one row per Promise to Pay) |
| `data/shared/dial_attempts.csv` | 51,105 | 16 | Call-level telemetry (`ring_duration_s`, `talk_duration_s`, `hangup_by`, `disposition`, `selection_propensity`) |
| `data/ps1_fake_ptp/call_transcripts.csv` | 39,194 | 8 | Turn-by-turn ASR transcripts (`call_id`, `turn_idx`, `speaker`, `start_ms`, `end_ms`, `text`) |
| `data/shared/accounts.csv` | 2,400 | 20 | Portfolio, income type, DPD, EMI, `salary_credit_day`, bounce reasons, past PTP counts |
| `data/shared/agents.csv` | 30 | 6 | Agent `channel`, `language_team`, `tenure_months`, `shift` |
| `data/shared/lenders.csv` | 6 | 4 | `lender_name`, `lender_type`, `kyc_address_format` |
| `data/shared/splits.csv` | 2,400 | 2 | Account-level `train` / `validation` / `test` split assignment |
| `data/shared/payments.csv` | 2,162 | 5 | Actual payment timestamps & amounts used to derive `is_kept` |
| `data/ps1_fake_ptp/post_call_events.csv` | 8,466 | 3 | Digital interaction logs (`payment_link_opened`, SMS replies, inbound callbacks) |
| `data/ps1_fake_ptp/annotated_ptp_sample.csv` | 200 | 3 | Expert human annotations (`annotated_type`, `annotator_confidence`) |

### 1.2 Timestamp Standardization (`parse_ts`)

Raw timestamp fields (`captured_ts`, `promised_date`, `attempt_ts`, `payment_ts`, `event_ts`) mix ISO-8601 (`YYYY-MM-DD...`) and day-first (`DD/MM/YYYY...`) strings. A custom `parse_ts` helper separates formats via regex (`^\d{4}-\d{2}-\d{2}`) before calling `pd.to_datetime` to prevent month/day transposition errors.

### 1.3 Denormalized Join Schema

Anchored on `ptps` (3,696 rows), tables are left-joined sequentially (`dial_attempts` on `attempt_id`, `accounts` on `account_id`, `lenders` on `lender_id`, `agents` on `agent_id`, `splits` on `account_id`, and `annotated_ptp_sample` on `ptp_id`), dropping duplicate overlapping columns (`channel`, `dialling_arm`, etc.) to yield a **3,696 × 52** master DataFrame (`master_df`).

### 1.4 Objective Ground Truth Construction (`is_kept`)

Because agent-logged dispositions can themselves be manipulated or inaccurate, ground truth is derived directly from `payments.csv`:

1. Match each PTP to all payments sharing its `account_id`.
2. Retain payments occurring inside `[captured_ts, promised_date + 3 days]`.
3. Sum valid payments into `paid_amount` (0 if none exist).
4. Set `A_target = promised_amount` (falling back to `emi_amount` when `promised_amount` is missing).
5. Define `is_kept = 1` if `paid_amount >= 0.8 * A_target`, else `0`.

| Split | Total PTPs | Kept (`is_kept = 1`) | Not Kept / Fake (`is_kept = 0`) | Fake Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 2,572 | 731 | 1,841 | 71.58% |
| **Validation** | 561 | 139 | 422 | 75.22% |
| **Test** | 563 | 161 | 402 | 71.40% |
| **All Splits** | **3,696** | **1,031** | **2,665** | **72.11%** |

> **Data Leakage Guard:** Immediately after constructing `is_kept`, all exploratory statistics, hypothesis tests, and encoding dictionaries are strictly computed on `train_df` (`split == 'train'`).

---

## 2. Target Validation, Label Quality & Bias Audits

### 2.1 Annotated Typology Balance & Reliability (`n = 139` in Train)

- **Class Balance (`annotated_type`):** `genuine_feasible` (38, 27.34%), `genuine_infeasible` (34, 24.46%), `escape` (24, 17.27%), `repeat_promiser` (18, 12.95%), `third_party` (15, 10.79%), `agent_recorded_or_pushed` (10, 7.19%). Overall max/min Imbalance Ratio = `3.80`.
- **Information Theory Metrics:** Shannon Entropy $H = 2.4476\text{ bits}$ ($H_{\max} = 2.5850\text{ bits}$, normalized $H / H_{\max} = 0.9469$, **5.46 effective classes of 6**); Gini impurity = `0.8020`. The six human categories are well balanced.
- **Annotator Confidence Independence:** Cross-tabulating `annotated_type` × `annotator_confidence` (`76` high, `54` medium, `9` low in train) yields $\chi^2 = 12.1515, p = 0.2750$, Cramér's $V = 0.2091$ — confidence noise is uniform across classes.
- **Confidence Weighting & Kish's Effective Sample Size:** Mapping `high=1.0`, `medium=0.7`, `low=0.3` (flagging low confidence as `is_unreliable_label`) retains **93.5%–97.0%** effective sample size per class (`n_eff / n_raw`).

### 2.2 Ground-Truth Alignment (`annotated_type` × `is_kept`)

Human audit labels strongly predict real payments ($\chi^2 = 42.9260, p < 0.0001$, Cramér's $V = 0.5557$):

- `escape`: **0.0%** kept (`100%` broken)
- `repeat_promiser`: **0.0%** kept (`100%` broken)
- `agent_recorded_or_pushed`: **10.0%** kept (`90.0%` broken)
- `genuine_infeasible`: **11.8%** kept (`88.2%` broken)
- `third_party`: **33.3%** kept (`66.7%` broken)
- `genuine_feasible`: **57.9%** kept (`42.1%` broken)

### 2.3 Continuous & Categorical Hypothesis Tests

- **Normality (Shapiro-Wilk on Train `n = 2,147` dial-linked calls):** `talk_duration_s` ($W=0.9904$), `ring_duration_s` ($W=0.9450$), and `selection_propensity` ($W=0.1797$, skewness $-5.287$) all reject normality ($p < 0.0001$), motivating non-parametric tests and tree ensembles.
- **Kruskal-Wallis H-test vs. `annotated_type`:**
  - `talk_duration_s`: $H = 37.1390, p < 0.0001, \eta^2 = 0.2416$ (**Significant**)
  - `ring_duration_s`: $H = 9.3747, p = 0.0950, \eta^2 = 0.0329$ (Not significant)
  - `selection_propensity`: $H = 2.8386, p = 0.7249, \eta^2 = -0.0163$ (Not significant)
- **Categorical Chi-Square Bias Checks vs. `annotated_type`:**
  - `income_type`: $\chi^2 = 20.76, \text{dof} = 10, p = 0.0228$, Cramér's $V = 0.2733$ (**Significant**)
  - `portfolio` ($p = 0.2298$), `lender_type` ($p = 0.5677$), `channel` ($p = 0.5752$), and `hangup_by` ($p = 0.7490$) show no significant bias at $n=139$ (lender dummies `lender_*` are retained as structural controls).
- **Spearman Correlation Check:** `promised_amount` and overdue amount correlate at $\rho \approx 0.96$, and `paid_amount` correlates at $\rho = 0.81$ with `is_kept` (target leakage); both raw monetary amounts and `paid_amount` are excluded from modeling.

---

## 3. Agent Behavior & Channel Dynamics

- **Channel Split (`is_bot`):** `tele_agent` (`2,841`, 76.9%), `field` (`605`, 16.4%), `voice_bot` (`250`, 6.8%). *Note: `is_bot` is engineered during analysis in `master_df` but excluded from `export_cols`.*
- **Shift Bunching (`shift_bunching_flag`):** The 99.9th percentile of human capture timestamps rounded up yields an inferred shift end of **19:00**. Calls in the final 30 minutes (`18:30–19:00`) capture **2.67 PTPs/min** vs. **2.11 PTPs/min** in the preceding 2 hours (flagging `80` of `3,446` human PTPs).
- **Language Team Target Encoding (`language_team_encoded`):** Train-only keep rates are mapped safely with global-mean fallback: `all` (`0.305`), `kanglish` (`0.299`), `hinglish` (`0.284`), `english` (`0.262`).
- **Agent Tenure Null Result:** Evaluating human-handled annotated PTPs (flagging `escape` + `agent_recorded_or_pushed`, overall rate 24.2%) across 20 agents found no statistically significant relationship (Spearman $\rho = -0.28, p = 0.228$; Chi-square across tenure bands `<=12m`, `13-36m`, `>36m` gives $p = 0.351$). Tenure is dropped.

---

## 4. Live Conversational Linguistics (NLP)

### 4.1 Normalization & Code-Mixing Audit

All `39,194` turns across `3,367` calls undergo:
- Replacement of 17 Devanagari phrases (`देखता हूँ` $\rightarrow$ `dekhta hoon`, `शायद` $\rightarrow$ `shayad`, `पक्का` $\rightarrow$ `pakka`, etc.) and Devanagari digits (`०–९` $\rightarrow$ `0–9`).
- Lowercasing, stripping bracketed tags (`[inaudible]`, `[name]`, `[lender]`), currency markers, punctuation, and elongated characters.
- Speaker canonicalization into `AGENT` vs. `BORROWER`.

An audit of **10,927** training borrower turns found **1,379 code-mixed turns (12.62%)** mixing English with Hindi or Kannada tokens—justifying multilingual keyword lexicons.

### 4.2 Linguistic Cue Keep Rates (Train, $n = 2,572$)

| Signal / Feature | Expressions Count | Share of PTPs | Keep Rate (Present) | 95% Wilson CI | Keep Rate (Absent) | Delta (pp) | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`has_firm`** (Strong Commitment) | 16 phrases | 23.4% (`601`) | **45.9%** | `[42.0%, 49.9%]` | 23.1% | **+22.8** | `< 0.0001` |
| **`has_vague`** (Vague Timing) | 17 phrases | 29.5% (`760`) | **23.4%** | `[20.5%, 26.6%]` | 30.5% | **−7.1** | `0.0003` |
| **`has_hedge`** (Hesitation / Hedging) | 23 phrases | 49.3% (`1,268`) | **26.3%** | `[24.0%, 28.8%]` | 30.4% | **−4.1** | `0.0236` |
| **`has_condition`** (Conditional) | 13 phrases | 6.2% (`160`) | **23.8%** | `[17.8%, 30.9%]` | 28.7% | −5.0 | `0.2068` |

Splitting hedging into finer sub-categories reveals a sharp behavioral contrast:
- **`category_A_uncertainty`** (pure uncertainty e.g., `"dekhta hoon"`, `"let me see"`, $n=228$): **17.5%** kept (`[13.2%, 23.0%]`)
- **`category_B_conditional`** (cash-flow contingent e.g., `"salary aayi toh"`, $n=61$): **27.9%** kept (`[18.2%, 40.2%]`)
- **Neutral baseline** ($n=2,283$): **29.5%** kept (`[27.7%, 31.4%]`)

### 4.3 Date Ownership & Hang-Up Latency

- **Date Proposer (`borrower_proposed_date` vs. `agent_proposed_date`):** Contrary to initial hypothesis, borrower-initiated dates (`n=313`) had a **24.0%** keep rate (`[19.6%, 29.0%]`) vs. **30.6%** (`[28.1%, 33.3%]`) when agent-initiated (`n=1,217`), a **−6.7 pp** gap (`1,042` unclear). Both flags are retained for tree interaction splits.
- **Hang-Up Latency (`seconds_to_hangup`):** Measured from the borrower's last agreement token to call end (`3,067` non-null). Medians are `3.0s` (kept) vs. `3.6s` (broken), Mann-Whitney $U = 1,011,474, p = 0.1064$ (weak standalone predictor).

---

## 5. Financial History & Capacity to Pay

- **`historical_keep_rate`:** Computed as `(prev_ptp_count - prev_ptp_broken) / prev_ptp_count` (`0.0` when no history). Accounts with $\ge 2$ past PTPs (`1,088` in train) show tri-modal behavior near `0.0`, `~0.55`, and `1.0`.
- **`is_high_risk_repeat_promiser`:** Grounded in high- and medium-confidence `repeat_promiser` annotations (both median `0.00` keep rate), flagging `(prev_ptp_count >= 2) & (historical_keep_rate == 0.0)` identifies **297** chronic repeat promisers.
- **`salary_proximity_score`:** Circular calendar distance `min(|d_salary - d_promise|, 30 - |d_salary - d_promise|)` computed on `1,162` PTPs with known `salary_credit_day`. `genuine_feasible` promises have median distance **2 days** vs. **9 days** for `genuine_infeasible`.
- **`hardship_score` & `composite_hardship_index`:** Scores bounce reasons (`2` for insufficient funds/balance/debit, `0` for technical/network or missing, `1` otherwise) multiplied by $\ln(1 + \text{dpd\_days})$.

---

## 6. Post-Call Engagement Tracking (24-Hour Window)

Out of `8,466` post-call events, **`5,541` occur within 24 hours** of capture (`2,944` PTPs, 79.7%). System-sent events (`payment_link_sent`: 2,393; `whatsapp_confirmation_sent`: 1,822) carry no borrower signal, leaving four borrower-initiated events:

$$\text{digital\_intent\_index\_24h} = \mathbb{I}(\text{link\_opened}) + \mathbb{I}(\text{reply\_yes}) + \mathbb{I}(\text{inbound\_call}) - \mathbb{I}(\text{reply\_no})$$

| `digital_intent_index_24h` | PTPs | Fulfilled | Fulfillment Rate |
| :---: | :---: | :---: | :---: |
| **−1** | 41 | 6 | **14.6%** |
| **0** | 2,549 | 574 | **22.5%** |
| **1** | 1,003 | 396 | **39.5%** |
| **2** | 102 | 55 | **53.9%** |
| **3** | 1 | 0 | 0.0% |

The Chi-square statistic is $\chi^2 = 141.90$ ($p = 1.11 \times 10^{-29}$). Individually, opening the payment link lifts fulfillment from **23.4% to 42.7%**, and replying `YES` lifts it from **26.5% to 44.6%**.

> **Leakage Boundary:** Because post-call events occur *after* promise capture, `digital_touchpoints_24h` and `digital_intent_index_24h` are exported for **Stage 2 (24h follow-up re-scoring)** and strictly excluded from the **Stage 1 capture-time model**.

---

## 7. Exported Feature Matrix Dictionary (`outputs/granular_unified_features.csv`)

The exported file contains **3,696 rows × 31 columns**:

| Category | Columns | Count | Used in Stage 1 ML? |
| :--- | :--- | :---: | :--- |
| **Identifiers & Targets** | `ptp_id`, `account_id`, `split`, `is_kept`, `annotated_type` | 5 | Split / Target (`is_fake = 1 - is_kept`) |
| **Label Metadata** | `confidence_weight`, `is_unreliable_label` | 2 | No (EDA quality controls) |
| **Agent & Channel** | `language_team_encoded`, `shift_bunching_flag` | 2 | Yes |
| **NLP Lexical & Timing** | `has_hedge`, `has_condition`, `has_vague`, `has_firm`, `category_A_uncertainty`, `category_B_conditional`, `borrower_proposed_date`, `agent_proposed_date`, `seconds_to_hangup` | 9 | Yes |
| **Financial & History** | `historical_keep_rate`, `is_high_risk_repeat_promiser`, `salary_proximity_score`, `hardship_score`, `composite_hardship_index` | 5 | Yes |
| **Post-Call Digital (24h)** | `digital_touchpoints_24h`, `digital_intent_index_24h` | 2 | No (reserved for Stage 2 re-scoring) |
| **Lender Controls (OHE)** | `lender_Fintech NBFC`, `lender_NBFC`, `lender_NBFC (MSME)`, `lender_NBFC-MFI`, `lender_Private bank`, `lender_Small finance bank` | 6 | Yes |

*(Note: During Stage 1 ML, speaker-prefixed transcript strings `full_text` are merged in memory from `call_transcripts.csv` and vectorized with TF-IDF inside `ColumnTransformer`.)*

---

## 8. Exported Figure Index (`images/`)

| File | Description | Report Figure |
| :--- | :--- | :---: |
| [`images/img1.png`](../images/img1.png) | Class frequency & percentage share of `annotated_type` (Train) | Fig. 2 |
| [`images/img2.png`](../images/img2.png) | `annotated_type` × `annotator_confidence` count and row-% heatmaps | Fig. 3 |
| [`images/img3.png`](../images/img3.png) | Continuous variable histograms & KDEs (`talk_duration_s`, `ring_duration_s`, `selection_propensity`) | Fig. 5 |
| [`images/img4.png`](../images/img4.png) | Violin plots of continuous call variables by `annotated_type` | Fig. 6 |
| [`images/img5.png`](../images/img5.png) | `annotated_type` composition by portfolio (Column-%) | Fig. 7 |
| [`images/img6.png`](../images/img6.png) | `annotated_type` composition by `lender_type` heatmap (Column-%) | Fig. 8 |
| [`images/img7.png`](../images/img7.png) | Actual keep rate (`is_kept`) across `annotated_type` classes | Fig. 1 |
| [`images/img8.png`](../images/img8.png) | Spearman rank correlation matrix across numeric columns (Train) | Fig. 4 |
| [`images/img9.png`](../images/img9.png) | Fake-promise rate by agent tenure with 95% Wilson CIs | Fig. 9 |
| [`images/img10.png`](../images/img10.png) | Linguistic cues vs. PTP keep rate with 95% Wilson CIs | Fig. 10 |
| [`images/img11.png`](../images/img11.png) | Hang-up latency (`seconds_to_hangup`) boxplot: kept vs. broken PTPs | Fig. 11 |
| [`images/img12.png`](../images/img12.png) | Historical keep rate histogram for accounts with $\ge 2$ past PTPs | Fig. 12 |
| [`images/img13.png`](../images/img13.png) | Distance to salary day boxplot: genuine feasible vs. infeasible | Fig. 13 |
| [`images/img14.png`](../images/img14.png) | Fulfillment rate vs. 24h Digital Intent Index and touchpoint count | Fig. 14 |
| [`images/img15.png`](../images/img15.png) | Test-set Precision-Recall curves across all six tuned classifiers | Fig. 15 |
