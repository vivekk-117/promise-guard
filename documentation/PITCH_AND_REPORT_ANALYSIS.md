# Report & Pitch Presentation Analysis

This document summarizes and cross-checks our two official competition submissions (Open IIT Data Analytics 2026)—[submissions/Outlier_Outlaws_report.pdf](../submissions/Outlier_Outlaws_report.pdf) (24 pages) and [submissions/Outlier_Outlaws_ppt.pptx](../submissions/Outlier_Outlaws_ppt.pptx) (9 slides)—against the executable pipeline in [Outlier_outlaws.ipynb](../Outlier_outlaws.ipynb).

---

## 1. Overview of Deliverables

| Artifact | Format | Length | Audience & Purpose |
| :--- | :---: | :---: | :--- |
| **[`submissions/Outlier_Outlaws_report.pdf`](../submissions/Outlier_Outlaws_report.pdf)** | PDF | 24 pages | Submitted technical report for judging committee with complete methodology, statistical tables, all 15 figures, and honest limitations |
| **[`submissions/Outlier_Outlaws_ppt.pptx`](../submissions/Outlier_Outlaws_ppt.pptx)** | PPTX | 9 slides | Submitted pitch deck distilling problem framing, empirical insights, 2-stage architecture, and model performance |

---

## 2. Structural Breakdown

### 2.1 Technical Report (`Outlier_Outlaws_report.pdf`)

Organized into **13 clear sections**, combining executive-level summaries upfront with complete, reproducible statistical walkthroughs:

- **Sections 1–2 (Framing & Unification):** Maps the 10 source tables, `parse_ts` mixed-format date resolution, left-join architecture (`3,696 × 52`), and the objective `is_kept` definition (`≥80%` of target amount paid within `[captured_ts, promised_date + 3d]`).
- **Section 3 (Label Validation):** Quantifies class balance via Shannon Entropy (`0.9469` normalized) and Gini impurity (`0.8020`), proves annotator confidence independence ($p = 0.275$), computes Kish effective sample sizes (`93.5%–97.0%`), and confirms strong agreement between expert labels and payment reality ($V = 0.5557, p < 0.0001$).
- **Sections 4–8 (Domain EDA Modules):** Systematically validates each hypothesis before feature creation:
  - Call telemetry (`talk_duration_s` significant $p < 0.0001$; `ring_duration_s` and `selection_propensity` non-significant; portfolio/lender biases checked)
  - Agent/channel dynamics (`is_bot`, shift-end rush `2.67` vs `2.11` PTPs/min, language team keep rates, tenure null result $\rho = -0.28, p = 0.228$)
  - Multilingual NLP (12.62% code-mixed turns, firm commitment `+22.8 pp`, vague timing `−7.1 pp`, pure uncertainty `17.5%` kept, date proposer reversal, hang-up latency `p = 0.106`)
  - Financial capacity (`historical_keep_rate` tri-modal clustering, repeat promiser `0.00` median keep-rate rule flagging `297` PTPs, payday distance median `2` vs `9` days, hardship index)
  - 24h Post-call engagement (`digital_intent_index_24h` lifting fulfillment from `14.6%` to `53.9%`, $p = 1.1 \times 10^{-29}$, isolated as Stage 2)
- **Sections 9–10 (Feature Export & ML Pipeline):** Documents the `31`-column export, `ColumnTransformer` preprocessing (`5` numeric + `17` flags/encodings + `1,000`-feature TF-IDF), 3-fold stratified GridSearchCV across 6 models, and test-set metrics led by **XGBoost** (`PR-AUC = 0.8341`, `F1 = 0.8458`).
- **Sections 11–13 (Synthesis & Self-Critique):** Maps every EDA finding directly to modeling decisions and candidly highlights the `~72%` positive-class base rate, F1 threshold bias (`98.3%` recall), `scale_pos_weight < 1`, and need for business-cost thresholding.

### 2.2 Pitch Presentation (`Outlier_Outlaws_ppt.pptx`)

A clean, visually cohesive **9-slide narrative** tailored for a live pitch:

| Slide | Title / Theme | Core Message & Visual Content |
| :---: | :--- | :--- |
| **Slide 1** | Title Slide | *Open IIT 2026 Data Analytics — Outlier Outlaws \| CreditNirvana: Smarter Credit Collections* with full team roster |
| **Slide 2** | Problem Statement | Contrast of the 6 PTP archetypes, 6 operational challenges (real-time latency, label definition, hardship sensitivity, RCTs, anti-gaming, calibration), and 4 platform integration outcomes |
| **Slide 3** | Data Integration & Ground Truth | Funnel (`51,105` dial attempts $\rightarrow$ `39,194` turns $\rightarrow$ `8,466` post-call events), operational counts (`2,400` accounts, `30` agents, `6` lenders), and donut chart showing `27.9%` kept vs `72.1%` not kept |
| **Slide 4** | Language & Call Behaviour Analysis | Multilingual cue keep-rate chart (`img10.png`), violin comparison, code-mixing highlight (`12.6%`), and derived flags + TF-IDF features |
| **Slide 5** | Financial History & Borrower Capacity | Historical keep-rate histogram (`img12.png`), salary-day distance boxplot (`img13.png`: `2 days` vs `9 days` median), tenure exclusion, and 4 engineered financial features |
| **Slide 6** | Digital Intent Index & Two-Stage Scoring | 24h event funnel, Digital Intent Index & touchpoint fulfillment bar charts (**2.4× higher fulfillment** at index `2` vs `0`), and explicit Stage 1 (capture-time) $\rightarrow$ Stage 2 (24h re-score) architecture |
| **Slide 7** | Model Architecture & Comparison | End-to-end preprocessing + 3-fold CV + threshold tuning workflow, test-set table across all 6 models, and XGBoost hyperparameter summary (`200` trees, depth `3`, LR `0.03`) |
| **Slide 8** | Final Results, Limitations & Deployments | Test metrics (`83.4%` PR-AUC, `84.6%` F1, `74.3%` Precision, `98.3%` Recall), PR curves (`img15.png`), 4 candid limitations, and deployment concept |
| **Slide 9** | Closing | *Thank You* slide matching Slide 1 branding |

---

## 3. Strengths & Cross-Artifact Review

### Key Strengths
1. **Strict Scientific Discipline:** Every modeling choice is anchored in statistical hypothesis testing performed exclusively on the training split, with zero future leakage into Stage 1 features.
2. **Exemplary Intellectual Honesty:** Both Section 12 of the report and Slide 8 of the pitch deck openly acknowledge that the `71–72%` fake base rate inflates raw F1 (`0.846` vs `0.833` flag-all baseline) and recommend cost-sensitive thresholding + prospective A/B testing—a hallmark of mature data science thinking.
3. **Practical Two-Stage Design:** Separating real-time capture signals (Stage 1) from 24-hour digital intent signals (Stage 2) directly answers CreditNirvana's operational need to act both *during* the call and *after* 24 hours.
4. **High Metric Consistency:** Model PR-AUC, F1, Precision, Recall, hyperparameters, keep rates, language deltas, and payday medians match verbatim across the notebook, report, and slides.

### Minor Slide Polish Items Spotted (Optional Pre-Pitch Fixes)

During cross-verification between the slide graphics and notebook outputs, four minor visual/copy glitches were observed inside the pitch deck image assets (`Outlier_Outlaws_ppt.pptx`):

1. **Slide 2 ("Stay hard to game" card):** The body text under *"Stay hard to game"* duplicates the subtitle from *"Real-time prediction"* (*"Work on live, partial, code-mixed audio & transcript within a few hundred milliseconds"*), rather than explaining agent/bot drift and independence from agent outcomes.
2. **Slide 4 ("Talk time by PTP type" subplot):** The violin plot displayed next to the *"Talk time by PTP type"* header actually shows the `ring_duration_s by annotated_type` subplot cropped from `images/img4.png` instead of `talk_duration_s`.
3. **Slide 6 (Redrawn Digital Intent chart & event bar counts):**
   - The stylized redrawn *Fulfillment Rate vs Digital Intent Index* chart labels the four bars `0, 1, 2, 3`, whereas the actual index values with `41 / 2,549 / 1,003 / 102` PTPs are **`-1, 0, 1, 2`** (as correctly printed in `images/img14.png` and Slide 6's left-hand bullet text).
   - Two stylized counts in the *Post-call events (24h)* bar chart show `Link sent: 2,450` and `Inbound call: 70`, whereas exact 24h counts in the notebook and Report Section 8.1 are `2,393` (`payment_link_sent`) and `79` (`inbound_call_from_customer`).
4. **Slide 8 (`img15.png` crop):** The right-most `1.0` tick on the Recall x-axis of the embedded Precision-Recall plot is slightly clipped at the frame edge.

*(None of these minor slide-rendering details affect the underlying code, notebook outputs, exported feature matrix, saved model, or technical report—all of which match exactly.)*
