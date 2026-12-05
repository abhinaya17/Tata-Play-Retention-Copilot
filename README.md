# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements the four-part synthetic-data capstone: a cleaned SQLite data foundation, churn prediction, subscriber segmentation and next-cycle revenue estimation, plus an offline support copilot. All records and policy files are synthetic. The Tata Play name is used only as a scenario; this is not real Tata Play data, an official product, or official company policy. Monetary values are INR.

The two supplied files, `generate_data.py` and `mock_llm.py`, are retained byte-for-byte unchanged. All language-model calls in the reproducible workflow use the supplied offline mock. No API key is needed.

## Reproduce

Use **Python 3.11 or 3.12** and SQLite 3.25 or newer. The pinned package versions below are the assignment's reference environment. Run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
```

Run Part A:

```bash
python src/part_a/data_audit.py
python src/part_a/anomaly_audit.py
python src/part_a/clean_data.py
python src/part_a/create_database.py
python src/part_a/run_sql.py
python src/part_a/verify_revenue.py
```

Run Part B:

```bash
python src/part_b/feature_engineering.py
python src/part_b/data_split.py
python src/part_b/preprocessing.py
python src/part_b/baseline.py
python src/part_b/train_models.py
python src/part_b/tree_experiment.py
python src/part_b/hyperparameter_tuning.py
python src/part_b/threshold_tuning.py
python src/part_b/final_evaluation.py
python src/part_b/leakage_experiment.py
python src/part_b/feature_importance.py
python src/part_b/logistic_coefficients.py
```

Run Part C:

```bash
python src/part_c/kmeans_experiment.py
python src/part_c/cluster_profiles.py
python src/part_c/assign_segments.py
python src/part_c/new_customer_assignment.py
python src/part_c/revenue_prediction.py
python src/part_c/correlation_analysis.py
python src/part_c/tune_revenue_models.py
python src/part_c/coefficient_stability.py
python src/part_c/retention_priority.py
```

Run Part D:

```bash
python src/part_d/llm_client_demo.py
python src/part_d/ticket_classification.py
python src/part_d/ticket_extraction.py
python src/part_d/rag_policy_assistant.py
python copilot.py
```

The first RAG run downloads `all-MiniLM-L6-v2` once and caches it. If PyTorch cannot be installed, use Chroma's ONNX embedding implementation by setting `TATAPLAY_USE_ONNX=1` before running `rag_policy_assistant.py` and `copilot.py`. State the backend used when submitting. The optional live endpoint switch is `LLM_MODE=live`; it reads `LLM_API_KEY` from the environment and `LLM_URL` (default OpenRouter-compatible URL). No live call is made by the default workflow, and no key belongs in this repository.

## Part A — Data foundation

### Audit and cleaning

The supplied generator reports exactly `subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. The raw subscriber export contains 2,415 rows, including 15 duplicate rows, leaving 2,400 unique subscribers. The raw recharge export contains 13,055 rows, including 60 duplicate rows and 10 recharge records for unknown subscriber IDs. There are 366 raw amount values that cannot be converted directly to numbers; after duplicate removal, 364 amounts are rebuilt from each subscriber's monthly recharge value. Six ages are outside the accepted 10–100 range and are set to missing. City and auto-renew spellings are standardized. Missing age, payment mode and next-cycle recharge values are retained for later model preprocessing rather than filled during data cleaning.

After cleaning, the project has 2,400 subscribers and 12,985 recharge rows. The cleaned subscriber file contains 104 missing ages, 114 missing payment modes and 514 missing next-cycle recharge targets. The successful recharge total independently verified from the cleaned recharge export is **INR 6,457,573**.

### SQL results

Q1 uses successful recharges and reports sum, average recharge amount and distinct subscribers by plan:

| Plan ID | Plan | Successful recharge total (INR) | Average recharge (INR) | Distinct subscribers |
|---|---|---:|---:|---:|
| P05 | Premium | 1,471,199 | 860.35 | 339 |
| P03 | Standard | 1,323,622 | 492.60 | 559 |
| P04 | Standard HD | 1,283,471 | 645.61 | 407 |
| P06 | Premium Plus | 1,262,398 | 1,075.30 | 228 |
| P02 | Basic | 782,554 | 326.61 | 493 |
| P01 | Basic Lite | 334,329 | 224.83 | 298 |

Q2 returns **76** subscribers with no successful recharge, of whom **68** have zero tenure. Q3's count of rank-1 subscriber rows by city is Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6 and Pune 4. The first four Kolkata rows are TP00074 and TP00917 (tied at INR 6,876, rank 1), followed by TP00143 and TP01355 (tied at INR 6,582, rank 3). `RANK()` leaves gaps after ties, `DENSE_RANK()` does not, and `ROW_NUMBER()` gives each row a unique sequential number. Q4 returns five successful recharge rows for TP00010; the running totals are INR 498, 996, 1,494, 1,992 and 2,490.

## Part B — Churn prediction

### Features, split and preprocessing

The April 2026 churn target is predicted from the observation window ending 31 March 2026. The shared `features.py` builder is used by both Part B and `copilot.py`; recharge-derived `n_success_6m`, `n_failed_6m` and `recency_days` are calculated in SQL as of 31 March 2026. There are 2,400 subscribers: 1,886 stayed (78.58%) and 514 churned (21.42%). The stratified split is 60/20/20: **1,440 train, 480 validation and 480 test**. Class counts are train 1,132/308, validation 377/103 and test 377/103 (stayed/churned).

The model uses 12 numeric and 4 categorical source features. The training-fitted imputer, scaler and one-hot encoder produce 31 columns. No missing value remains after transformation. The learned median age is **38.0**; the training scaler's tenure mean is **22.65**, compared with the full dataset mean of **22.46**. The two leakage columns (`closure_request_logged` and `next_cycle_recharge_inr`) are excluded from every final model.

The leakage experiment, on the same training and validation rows, gives clean-model accuracy/F1 of **0.823/0.514** and leaky-model accuracy/F1 of **0.983/0.961**. The improvement is artificial: closure-request information and a post-outcome recharge target reveal information unavailable at prediction time. They are excluded from the production feature pipeline.

### Baseline and model experiments

The always-stays validation baseline has accuracy **0.785** and churn F1 **0.000**. Logistic Regression (`max_iter=1000`) has validation accuracy **0.833**, precision **0.646**, recall **0.495** and F1 **0.560**. The unrestricted Decision Tree and default 100-tree Random Forest each reach training accuracy **1.000**; their validation F1 values are **0.459** and **0.514** respectively.

Decision-tree depth sweep:

| Max depth | Training accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The training accuracy rises as the tree becomes more complex, while validation F1 peaks at depth 6 and then falls. This widening gap is evidence of overfitting: a greedy tree can keep fitting increasingly specific patterns in its training rows that do not generalize.

### Cross-validation tuning

Both searches use the training rows only, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and F1 scoring. Logistic Regression tests five C values; its best setting is C=100 with mean CV F1 **0.507** and standard deviation **0.035**. Random Forest tests 45 combinations (225 fits); its best setting is `max_depth=8`, `max_features=5`, `n_estimators=100`, with mean CV F1 **0.439** and standard deviation **0.061**. Logistic Regression is more consistent across folds because its standard deviation is lower; this matters because a model whose performance varies less across samples is less dependent on a fortunate split.

### Cost-based threshold and final test

For each tuned model, validation probabilities are evaluated at thresholds 0.10–0.90 in 0.05 increments. The cost is INR 1,200 per missed churner plus INR 300 per unnecessary offer. The minimum validation costs are:

| Model | Selected validation threshold | Validation cost (INR) |
|---|---:|---:|
| Random Forest | 0.30 | 53,100 |
| Logistic Regression | 0.20 | 56,400 |

Random Forest is selected because it has the lower validation cost by INR 3,300. Logistic Regression is simpler to explain and has more stable cross-validation performance, while Random Forest offers a modest validation-cost advantage and its feature importances can help the retention desk understand the strongest overall drivers; the trade-off is that an individual tree-ensemble prediction is less transparent than a linear score. The final test set was evaluated only after selecting the model and threshold on validation data.

| Test metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Threshold | 0.30 | 0.20 |
| TN / FP / FN / TP | 310 / 67 / 29 / 74 | 275 / 102 / 17 / 86 |
| Precision | 0.525 | 0.457 |
| Recall | 0.718 | 0.835 |
| F1 | 0.607 | 0.591 |
| Business cost (INR) | 54,900 | 51,000 |

The selected Random Forest costs **INR 54,900**, which is 44.4% of the no-action cost of INR 123,600 and below the assignment ceiling of INR 74,160. It meets the minimum recall (0.55) and F1 (0.50) bars. Offering everyone would cost INR 113,100. `outputs/churn_model.joblib` stores the selected fitted pipeline; loading it again reproduces the test predictions exactly. `outputs/test_scores.csv` contains 480 test subscribers and the required `subscriber_id`, `churn_probability` and `churned` columns.

The five largest Random Forest feature importances are `support_calls_90d` (0.196), `recency_days` (0.091), `tenure_months` (0.082), `n_success_6m` (0.079) and `hd_hours_per_week` (0.067). Logistic-regression coefficient signs include `support_calls_90d` positive (+1.075: more support calls increase predicted churn), `tenure_months` negative (−0.511: longer tenure lowers predicted churn) and `n_failed_6m` positive (+0.211: more failed recharges increase predicted churn).

The training set is used to fit imputers, scalers, encoders, cross-validation searches and model coefficients. The validation set is used for model/threshold selection. The test set is used once for the final comparison and saved scores; no preprocessing statistic or threshold search sees test rows.

## Part C — Segments, revenue and retention priority

### Segmentation

KMeans is evaluated for K=2 through K=8 using tenure, weekly viewing hours and monthly recharge amount. Results:

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.22 | 0.4199 |
| 3 | 2,812.96 | 0.3464 |
| 4 | 2,193.93 | 0.3400 |
| 5 | 1,781.09 | 0.3434 |
| 6 | 1,502.48 | 0.3440 |
| 7 | 1,292.83 | 0.3638 |
| 8 | 1,191.42 | 0.3355 |

K=2 has the best silhouette score, but K=4 is retained to provide more useful business profiles. Segment names are assigned from the observed profiles rather than relying on arbitrary KMeans cluster IDs.

| Segment | Subscribers | Average tenure (months) | Average viewing hours/week | Average monthly recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Budget / Regular | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Loyal / Engaged | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The hand-worked new-customer example (tenure 4 months, 15 viewing hours/week, INR 520 monthly recharge) is assigned to At-Risk. Its distance to the At-Risk centroid is 0.1529, compared with 1.7083 to Budget / Regular, 2.0937 to Loyal / Engaged and 3.1170 to Premium.

### Revenue model and priority list

The revenue target is `next_cycle_recharge_inr` for non-churned subscribers with a known target. The exact seven predictors are `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched` and `support_calls_90d`. Linear Regression, Ridge and Lasso all use median imputation and StandardScaler.

| Model | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|
| Linear Regression | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.9930 | 20.12 | 24.66 |
| Lasso | 0.9931 | 19.99 | 24.54 |

Five-fold shuffled CV selects Ridge alpha **0.1** (mean CV R² 0.9941) and Lasso alpha **0.5** (mean CV R² 0.9941). Lasso shrinks `tenure_months`, `hours_watched_per_week` and `channels_watched` to zero in this fit. The coefficient-stability experiment writes the fold-wise Linear/Ridge coefficients to `outputs/revenue_coefficient_stability.csv`.

The correlation analysis identifies absolute correlations above 0.9 for viewing hours with HD hours (0.980), sports hours (0.949) and channels watched (0.941), and HD hours with sports hours (0.929) and channels watched (0.925). These correlated engagement features can make individual linear-model coefficients unstable even when predictions remain accurate.

`outputs/retention_priority.csv` ranks the 15 highest `churn_probability × predicted_next_recharge_inr` subscribers from the test scores. Their predicted revenue at risk sums to **INR 8,716.25**; **12 of the 15** actually churned in the synthetic target period. This is a demonstration of ranking, not a forward-looking estimate: the list is selected from test subscribers whose outcomes are available for evaluation.

## Part D — Support copilot

### LLM client and prompt classification

`llm_client.py` builds the required request payload and headers, uses `mock_llm.post` by default, retries only HTTP 429 up to three times with 0.05/0.10/0.20 second backoff, raises on 400/401/404 and warns when `finish_reason` is `length`. The demo script verifies 401 for missing authorization, 404 for a wrong URL, `length` with `max_tokens=3`, no memory across separate calls, memory within one message history, and 30 successful logical calls with exactly 3 recovered rate limits and 33 total mock posts.

The LangChain classifier is implemented as `ChatPromptTemplate | invoke_prompt | StrOutputParser()`. The mock-based prompt results are weak prompt **0/146** valid labels, zero-shot **146/146** valid with **123/146 (84.25%)** correct, and few-shot **146/146** valid with **142/146 (97.26%)** correct. The mock's 146-call prompt runs recover 18 rate-limited posts each. The four few-shot errors are T0041, T0094, T0110 and T0136. Each mixes two intents (for example, a plan change plus recharge wording, or a cancellation phrase plus a signal issue); the classifier should be improved with multi-intent detection and a priority rule or a multi-label intermediate step before mapping to one required label. Chain-of-thought prompting may be useful for complex tickets where the model must compare several facts or explain a multi-step decision. It is unnecessary here because the task is a constrained four-label classification with clear examples, and extra reasoning tokens add cost without improving the deterministic mock's result.

### Pydantic extraction

`TicketRecord` uses an optional subscriber ID, a five-value category Literal, urgency constrained to 1–5 and a boolean refund flag. Pydantic converts urgency string `"3"` to integer `3`; urgency `9` raises a `less_than_equal` validation error on `urgency`; category `"refund"` raises a `literal_error` on `category`. The LangChain extraction chain embeds `PydanticOutputParser` instructions in the system prompt, sends the exact ticket text as the human message, retries validation twice with the prior assistant reply and a `VALIDATION ERROR:` user message, and records unresolved cases as `manual_review` instead of stopping the batch.

The assignment's reference run is 118 first-attempt valid, 28 valid after one retry and 4 manual-review tickets. The 32 first-attempt failures comprise 16 non-JSON replies (12 wrapped in chatty prose and 4 unreadable tickets) and 16 schema failures (6 urgency values of 7 and 10 invalid categories). The reference run recovers 23 rate-limited responses; among 146 valid records, 31 request refunds and 75 have a null subscriber ID. These are the supplied mock's reference checkpoints; regenerate `outputs/ticket_extractions.jsonl` in the pinned environment before submission and confirm the measured counts. In production, manual-review tickets should enter a human support queue, remain excluded from automated actions and retain the original text plus validation errors for audit.

### Vector policy retrieval

`rag_policy_assistant.py` chunks the five policy files using size 400 and overlap 60 (step 340), embeds with `all-MiniLM-L6-v2`, stores unique chunk IDs and `{source, chunk}` metadata in an in-memory Chroma collection configured for cosine distance, and reports similarity as `1 − distance`. The exact chunk counts are 13 total: cancellation 2, plan change 3, recharge/refund 3, retention offers 3 and technical support 2.

The assignment reference evaluation for the 16 policy questions is 12/12 answerable questions with the correct source in the top three and 12/12 top-one source hits; the keyword baseline is 9/12. The reference answerable top-one similarity range is 0.334–0.637; the four unanswerable similarities are 0.069, −0.047, 0.295 and 0.304. The midpoint rejection threshold is approximately 0.32, leaving only about 0.03 separation between the answerable and unanswerable ranges. The reference grounded prompt contains all 12 expected facts and returns the exact fallback for all four unanswerable questions; the ungrounded prompt returns the same confident invented answer for every question.

The 200/30 experiment produces 25 chunks; the expected fact is present in the top three for 11/12 answerable questions and 8/12 grounded answers contain it, compared with 12/12 for both measures at 400/60. Smaller chunks can separate a condition from its qualifying exception or separate a rule from the sentence that defines it, leaving the model with incomplete context. The evaluation script prints the actual closest unanswerable question and measured similarity values when run; these embedding-dependent results must be regenerated in the pinned environment rather than inferred from the reference values.

### Retention Copilot

`copilot.py` implements `build_brief(subscriber_id)`: it reads tenure and failed-recharge counts from SQLite, rebuilds the same Part B feature row, reloads the saved churn model and asserts its score agrees with the stored score to four decimals, reads the segment, retrieves the top three policy chunks and validates a JSON response with `RetentionBrief`. It checks subscriber ID, risk band, real policy filename, required retention-offer source and the offer decision against the policy rule.

Risk bands are High at probability ≥0.40, Medium at ≥0.20 and Low otherwise. For this project's current top-15 probability file, the computed split is 14 High and 1 Medium; the corresponding policy-rule action counts are 4 setup-call/grace-extension offers, 4 loyalty discounts, 6 free add-on packs and 1 no-offer result. These are the expected counts from the current saved priority facts; actual validated briefs must be regenerated with Chroma/LangChain installed. The supplied assignment reference build instead reports 13 High, 2 Medium and action counts 4, 4, 5 and 2. All briefs must cite `retention_offers_policy.txt`.

**Execution note:** The local editing container used for this update has Python 3.13 and does not have `langchain-core` or `chromadb` installed; outbound package installation was unavailable. Parts A–C and the LLM client/mock demonstrations were executed and checked here. Part D's LangChain extraction/classification chain, Chroma vector evaluation and end-to-end Copilot were syntax-checked but could not be executed in this container. The grader's required Python 3.11/3.12 environment and `pip install -r requirements.txt` are needed to regenerate and verify the Part D outputs. Do not treat stale Part D output files from the original project as current results.

## Limitations and Next Steps

- All subscriber records, support tickets and policies are synthetic; the metrics are not evidence of real customer behaviour or official policy.
- Churn prediction uses one synthetic observation window. A real deployment needs temporal validation and monitoring for drift.
- The top-15 priority list is drawn from the test cohort, so it demonstrates the calculation but is not an unbiased prospective deployment evaluation.
- Revenue-model performance is unusually high on generated data; it may reflect synthetic target construction and should not be generalized.
- The vector-RAG similarity gap between answerable and unanswerable questions is narrow, so borderline questions can flip with an embedding/library build. Human review is appropriate for low-confidence policy answers.
- The offline mock is deterministic and is not a real language model. Production use would require model evaluation, security review, privacy controls, policy-owner approval and ongoing human oversight.
- Four unreadable or persistently invalid extraction cases require a human review path; they must never be silently discarded or automatically actioned.
