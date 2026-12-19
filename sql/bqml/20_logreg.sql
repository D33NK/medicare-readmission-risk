-- In-warehouse logistic regression. Log-transforms mirror the Python pipeline.
CREATE OR REPLACE MODEL `${WORK}.readmit_logreg`
TRANSFORM (
  LN(1 + los_days) AS log_los, LN(1 + n_claims_index_stay) AS log_claims_index,
  age, female,
  -- Explicit indicators with White (8527) as reference. BigQuery ML's automatic one-hot keeps
  -- every level, which duplicates the intercept: weights drift to large offsetting values
  -- (all three were about -1.3) and global attributions rank race first for no real reason.
  IF(race_concept = '8516', 1, 0) AS race_black,
  IF(race_concept = '0', 1, 0)    AS race_unknown,
  LN(1 + prior_ip_claims) AS log_prior_ip,
  IF(days_since_last_ip IS NULL, 0, 1) AS had_prior_ip,
  IFNULL(LN(1 + days_since_last_ip), 0) AS log_days_since_last_ip,
  LN(1 + prior_op_days) AS log_prior_op_days, LN(1 + prior_op_claims) AS log_prior_op_claims,
  LN(1 + n_distinct_dx) AS log_distinct_dx, LN(1 + n_dx_index_stay) AS log_dx_index_stay,
  dx_chf, dx_diabetes, dx_copd, dx_ckd, dx_ihd, dx_stroke, dx_htn, dx_afib,
  dx_cancer, dx_depression, dx_dementia, dx_sepsis,
  LN(1 + n_rx_fills) AS log_rx_fills, LN(1 + n_distinct_drugs) AS log_distinct_drugs,
  LN(1 + n_procedures_index_stay) AS log_procs_index,
  readmit_30d
)
OPTIONS (
  model_type = 'LOGISTIC_REG',
  input_label_cols = ['readmit_30d'],
  data_split_method = 'NO_SPLIT',
  l2_reg = 1.0,
  max_iterations = 30,
  enable_global_explain = TRUE
) AS
SELECT * EXCEPT (stay_id, person_id, dis_year, split)
FROM `${WORK}.model_table`
WHERE split = 'train';
