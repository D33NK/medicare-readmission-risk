# Who comes back within 30 days: Medicare readmission risk in BigQuery

A discharge-time model for 30-day all-cause readmission, built on CMS Medicare data in BigQuery's public datasets. The SQL does the heavy lifting (episode construction, labels, point-in-time features, a leakage-proof split, a BigQuery ML baseline). Python adds model comparison, recalibration, a patient-clustered bootstrap, an out-of-time drift test, and subgroup checks. A Streamlit dashboard turns it into the question a care team actually asks: *if we can call k% of discharges, how many readmissions do we reach?*

A second, smaller track uses the **real** CMS inpatient payment files to show how much Medicare pays different hospitals for the same diagnosis, adjusted for case mix.

## Results

Built and evaluated in BigQuery on 2026-12-18. Test set: 204,836 index stays from patients never seen in training.

| | Value |
|---|---|
| Index stays (train / valid / test) | 618,624 / 205,827 / 204,836 from 677,261 patients |
| 30-day readmission rate | 7.9% pooled (12.8% in 2008, 7.3% in 2009, 4.0% in 2010) |
| Chosen model (by validation AUC) | Gradient-boosted trees, 0.643 vs 0.639 for logistic |
| Test AUC, 95% CI (patient bootstrap, 200 reps) | GBM 0.640 (0.636 to 0.644); logistic 0.637 (0.633 to 0.641) |
| GBM minus logistic, paired | +0.003 AUC (+0.001 to +0.004) |
| Calibration before recalibration (GBM) | mean predicted 12.7% vs 7.9% observed; slope 1.79, intercept −0.54; Brier skill −1.3% |
| Calibration after Platt scaling on validation | slope 0.99, intercept −0.005, O/E 1.00, ECE 0.003; Brier 0.0711, skill +1.9% |
| Subgroups (O/E, AUC) | age bands 0.97–1.01, AUC 0.63–0.65; female 0.99 / male 1.01 |
| Out-of-time (logistic, train ≤2009, test 2010) | AUC 0.604; O/E 0.55 before, 0.98 after an intercept-only update |
| Top 10% by risk | reaches 20.3% of readmissions; 1 in 6.3 flagged is readmitted vs 1 in 12.7 at random (2.0x lift) |

**Interpretation.** The model ranks risk modestly (AUC about 0.64), which is what SynPUF allows: CMS synthesized it so that relationships between variables are weakened. The useful results are about calibration. Both BigQuery ML models produced biased probabilities out of the box, and the boosted model's raw probabilities were worse than predicting the average rate for everyone. Pre-specified Platt scaling fitted on validation patients fixed that on test, and calibration holds across age and sex. It does not hold within a single discharge year (O/E 1.38 in 2008, 0.64 in 2010), because the base rate falls each year and the model is not told the year. The out-of-time test shows the operational fix: a one-parameter intercept update on recent data restores calibration without retraining. Gradient boosting's edge over logistic regression is statistically detectable but practically negligible; for a deployed tool the logistic model's transparency would usually win.

**What the model leans on.** In both models: diagnosis breadth (distinct diagnoses in the lookback), prior outpatient and inpatient use, heart failure, sepsis, COPD. These are frailty and utilization signals, not causes.

**Payment analytics (real CMS FY2015 data).** For the same DRG, the 90th-percentile hospital is paid 2.1 to 3.0 times the 10th-percentile hospital among the 15 widest-spread DRGs billed by at least 100 hospitals. Pooled, hospitals worse than national on more readmission measures are paid 2.6% above what their case mix predicts; those better on more are paid 4.2% below. That is a correlation; area wage adjustments and teaching status raise payments and may also track readmission scores. Across the 91 DRGs present in all five years, the discharge-weighted mean payment rose from $9,532 (FY2011) to $10,723 (FY2015), about 12.5%.

## Data

| Source | What it is | Used for |
|---|---|---|
| `bigquery-public-data.cms_synthetic_patient_data_omop` | CMS DE-SynPUF, 2008–2010 Medicare claims for ~2M **synthetic** beneficiaries, converted to OMOP CDM v5.2 | Patient-level cohort, labels, features, model |
| `bigquery-public-data.cms_medicare` | Real CMS aggregate files: inpatient charges by hospital × DRG (FY2011–2015), Hospital General Information | Payment-variation SQL and dashboard section |

SynPUF is synthetic. CMS built it for software development and says correlations between variables were weakened, so treat the AUC as a property of this file, not of real Medicare. That is a feature for a portfolio: the work being judged is the method, and a modest, honestly-calibrated AUC with a tight interval is more credible than an impressive one.

Things the BigQuery copies get wrong or differ on, each found by querying and handled in the SQL:

The SynPUF dataset has **no `visit_occurrence` table**. Inpatient claims are rebuilt from `condition_occurrence`, where every diagnosis row from an inpatient claim has `condition_type_concept_id = 38000200` and carries the claim id in `visit_occurrence_id` (1.33M claims, 754K patients). Outpatient and carrier claims share one type code (`38000230`), so prior outpatient use is counted as days and claims with any non-inpatient claim. The procedure date column is truncated to `procedure_dat`. Claims per person fall sharply in 2009–2010, so readmission rates fall by year (the out-of-time test addresses it). Transfers and interim bills appear as separate inpatient claims; merging them removed 47,887 claims that would otherwise have looked like readmissions.

In `cms_medicare`, `hospital_general_info` has counts of readmission measures better or worse than national rather than one comparison field, so the category is derived from the counts. The charges file drops leading zeros from 478 hospital CCNs (`10019` for `010019`); padding with `LPAD` cut unmatched hospitals from 581 to 120.

## Method

**Cohort** (`sql/model/10`, `11`). Inpatient claims (rebuilt from `condition_occurrence`, see Data) are merged into episodes when they overlap or start within a day of the previous discharge, using a gaps-and-islands pattern with a running max. Index stays: admission on or after 2008-07-01 (leaving a full 180-day lookback), discharged alive, at least 30 days of data after discharge. Label: next episode starts within 30 days. Deaths after discharge without readmission stay in as label 0 and are flagged as a competing risk.

**Features** (`sql/model/12`). Everything is measured at or before discharge. Utilization and prescriptions use the 180 days before admission; diagnoses use the lookback through discharge, since index-stay diagnoses are coded by then. Features: age, sex, race, length of stay, prior inpatient/outpatient/carrier visits, days since last inpatient stay, 12 Elixhauser-style condition flags from ICD-9 codes, diagnosis counts, prescription fills and distinct drugs, procedures during the stay. A test (`tests/test_sql_templates.py`) fails if the feature SQL ever references the label or anything after discharge.

**Split** (`sql/model/13`). Patients, not stays, are hashed into train (60%), valid (20%), test (20%), so no patient appears in two splits; the SQL file ends with a check that returns 0. The test set is scored once.

**Models.** Two paths share the same split, metrics, and dashboard. The in-warehouse path (`sql/bqml/20`–`25`, used for the results above) trains a BigQuery ML logistic regression (log-transformed counts, race reference-coded) and a boosted tree classifier, then does all evaluation in SQL: exact Mann–Whitney AUC, Platt scaling and calibration slope/intercept by Newton–Raphson in BigQuery scripting, a Poisson bootstrap over patients, deciles, capture curve, ROC points, subgroups. Only a few hundred summary numbers leave BigQuery. The local path (`src/medrisk/train.py`) does the same with scikit-learn on a downloaded model table and adds isotonic calibration and permutation importance. In both, the model is chosen on validation AUC and recalibration is pre-specified as Platt scaling fitted on validation.

A BigQuery ML pitfall worth knowing: its automatic one-hot encoding keeps every level of a categorical, which duplicates the intercept. The race weights drifted to about −1.3 each and global explanations ranked race first by a factor of ten, while readmission rates by race differed by under a point. Explicit indicators against a reference level fixed it (`sql/bqml/20`).

**Evaluation** (`sql/bqml/22`–`25`, `src/medrisk/metrics.py`). AUC with a 95% CI from a bootstrap that resamples patients (stays from one person are correlated, so a row bootstrap is too narrow), and the paired AUC difference between models. AUPRC, Brier and Brier skill, calibration intercept and slope, expected calibration error, reliability by decile with Wilson intervals, precision/recall/lift at each top-k%. Subgroups by age band and sex. Out-of-time: retrain on ≤2009, score 2010 test patients, then update only the intercept on 2010 validation patients and re-score.

**Payment analytics** (`sql/analytics`). DRG price spread across hospitals (discharge-weighted means, P10/P90 with `APPROX_QUANTILES`, window ranks); a case-mix-adjusted hospital payment index by indirect standardization, joined to CMS's readmission rating; a 2011–2015 payment trend across a wildcard table with `LAG` and `FIRST_VALUE`, restricted to a balanced DRG panel because FY2011–2013 only include the top 100 DRGs.

## Run it

```bash
make install
# edit config.yaml: gcp_project (a free BigQuery sandbox project works; no billing needed)
gcloud auth application-default login
make schema        # tables, columns, and claim-type codes; fix config.yaml if they differ
python -m medrisk.pipeline analytics
python -m medrisk.pipeline cohort
python -m medrisk.pipeline bqml          # trains both models (the boosted model takes ~25 min)
python -m medrisk.bq_artifacts --fetch   # pulls the small eval_* tables, writes artifacts/
make dashboard
make test
```

The build scanned about 60 GB of the 1 TB monthly free query tier. In the BigQuery sandbox, tables expire after 60 days; the SQL rebuilds everything, and `data/bq_results.json` keeps the evaluation numbers. The local scikit-learn path (`python -m medrisk.pipeline extract && make train`) needs to download the 1M-row model table and suits a billed project.

No GCP yet? `make demo && make train && make dashboard` runs everything on fake data with the same schema; the dashboard shows a red banner until real data replaces it.

```
sql/00_schema_check.sql            columns and claim-type codes in the BigQuery copy of SynPUF
sql/analytics/01-03                real CMS payment analytics
sql/model/10-14                    claims → episodes → labels → features → model table → profile
sql/bqml/20-21                     BigQuery ML logistic regression and boosted trees
sql/bqml/22-25                     scoring, exact AUC, patient bootstrap, calibration, out-of-time
src/medrisk/pipeline.py            renders ${...} templates, runs scripts, extracts tables
src/medrisk/bq_artifacts.py        eval_* tables → dashboard artifacts
src/medrisk/train.py               local path: scikit-learn models and evaluation
src/medrisk/metrics.py             calibration slope/intercept, ECE, capture@k, cluster bootstrap
data/bq_results.json               the evaluation numbers behind the Results table
dashboard/app.py                   Streamlit dashboard
tests/                             metric correctness, SQL rendering, leakage guard
```

## Four-week plan

**Week 1: data and SQL.** The build is done; this week is for owning it. Re-run every SQL file yourself and read the outputs. Rewrite the Data section's findings in your own words. Spot-check 20 patients by hand: pull their claims, rebuild their episodes on paper, confirm the labels.

**Week 2: one improvement of your own.** Add one feature family (prior costs from the OMOP `cost` table, or the index stay's principal diagnosis group) and keep it only if validation AUC improves. Or add discharge year handling and show what it does to within-year calibration.

**Week 3: evaluation depth.** Be able to explain every number in the Results table in one sentence. Write up the two surprises already found (the raw BigQuery ML miscalibration, the one-hot race artifact) as short notes; they are better interview material than the AUC.

**Week 4: dashboard and story.** Replace the demo data, finish the Results table and interpretation, record a three-minute walkthrough, and write the limitations section in your own words. Push to GitHub with a clean commit history.

## How to talk about it

Lead with one sentence of result and one of method, then go where the interviewer goes.

For consulting and applied-AI teams (BCG X), lead with the capacity question and the hospital payment index: a model is useful when it changes who the care team calls, and the payment index is the kind of benchmark a client would pay for. For policy research (Mathematica), lead with the cohort definition and how it differs from the CMS Hospital-Wide Readmission measure, the pre-specified analysis plan, the competing-risk handling, and the subgroup calibration. For fintech and credit risk, lead with calibration and drift: the out-of-time test is a model-monitoring story, and recalibration-in-the-large is the same move as adjusting a PD model to a new default rate. For clinical data companies (Tempus), lead with OMOP: concept IDs, visit types, ICD-9 source codes, episode logic, and point-in-time feature construction from longitudinal claims.

This project covers SQL, a clean predictive pipeline, and evaluation rigor well. It does not cover causal inference, NLP, genomics, or production deployment, so if a role leans on one of those, expect follow-up questions there.

## Limitations

The data are synthetic, so no finding here describes real beneficiaries. The readmission definition is simplified relative to CMS: all-cause, no planned-readmission exclusions, no risk adjustment for hospital, and no requirement of continuous fee-for-service enrollment. Condition groups are prefix-based approximations of Elixhauser. Patients with several index stays contribute more than once (handled in the bootstrap, not in fitting). Permutation importance is predictive, not causal. The payment data are hospital-level aggregates with CMS suppression of small cells, so the index says nothing about individual patients.
