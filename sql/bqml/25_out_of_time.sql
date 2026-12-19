-- Out-of-time check: refit the logistic model on stays discharged <= 2009, recalibrate on
-- <= 2009 validation patients, score 2010 test patients, then update only the intercept
-- using 2010 validation patients. Logistic is used here for speed and cost in the sandbox;
-- the README notes this when the chosen model is the GBM.
DECLARE a FLOAT64 DEFAULT 0.0;  DECLARE b FLOAT64 DEFAULT 1.0;  DECLARE i INT64 DEFAULT 0;
DECLARE g0 FLOAT64; DECLARE g1 FLOAT64; DECLARE h00 FLOAT64; DECLARE h01 FLOAT64; DECLARE h11 FLOAT64;
DECLARE shift FLOAT64 DEFAULT 0.0;

CREATE OR REPLACE MODEL `${WORK}.readmit_logreg_le2009`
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
OPTIONS (model_type = 'LOGISTIC_REG', input_label_cols = ['readmit_30d'],
         data_split_method = 'NO_SPLIT', l2_reg = 1.0, max_iterations = 30) AS
SELECT * EXCEPT (stay_id, person_id, dis_year, split)
FROM `${WORK}.model_table` WHERE split = 'train' AND dis_year <= 2009;

CREATE OR REPLACE TABLE `${WORK}.oot_scored` AS
SELECT split, dis_year, readmit_30d AS y,
       LN(p / (1 - p)) AS lp
FROM (
  SELECT split, dis_year, readmit_30d,
         (SELECT prob FROM UNNEST(predicted_readmit_30d_probs) WHERE label = 1) AS p
  FROM ML.PREDICT(MODEL `${WORK}.readmit_logreg_le2009`,
                  (SELECT * FROM `${WORK}.model_table` WHERE split IN ('valid', 'test')))
);

WHILE i < 10 DO
  SET (g0, g1, h00, h01, h11) = (
    SELECT AS STRUCT SUM(y - mu), SUM((y - mu) * lp), SUM(mu * (1 - mu)),
                     SUM(mu * (1 - mu) * lp), SUM(mu * (1 - mu) * lp * lp)
    FROM (SELECT y, lp, 1 / (1 + EXP(-(a + b * lp))) AS mu
          FROM `${WORK}.oot_scored` WHERE split = 'valid' AND dis_year <= 2009));
  SET (a, b) = (SELECT AS STRUCT
                  a + (h11 * g0 - h01 * g1) / (h00 * h11 - h01 * h01),
                  b + (h00 * g1 - h01 * g0) / (h00 * h11 - h01 * h01));
  SET i = i + 1;
END WHILE;

SET i = 0;
WHILE i < 10 DO
  SET shift = shift + (SELECT (SUM(y) - SUM(mu)) / SUM(mu * (1 - mu))
                       FROM (SELECT y, 1 / (1 + EXP(-(a + b * lp + shift))) mu
                             FROM `${WORK}.oot_scored` WHERE split = 'valid' AND dis_year = 2010));
  SET i = i + 1;
END WHILE;

CREATE OR REPLACE TABLE `${WORK}.eval_out_of_time` AS
WITH t AS (
  SELECT y, 1 / (1 + EXP(-(a + b * lp))) AS p_before, 1 / (1 + EXP(-(a + b * lp + shift))) AS p_after
  FROM `${WORK}.oot_scored` WHERE split = 'test' AND dis_year = 2010
),
g AS (SELECT p_before AS p, COUNTIF(y = 1) pos, COUNTIF(y = 0) neg FROM t GROUP BY 1),
cm AS (SELECT *, SUM(neg) OVER (ORDER BY p ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) nb FROM g)
SELECT
  (SELECT SUM(pos * (IFNULL(nb, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) FROM cm) AS auc,
  COUNT(*) AS n, AVG(y) AS base_rate,
  AVG(p_before) AS mean_pred_before, SUM(y) / SUM(p_before) AS o_to_e_before,
  AVG(POW(y - p_before, 2)) AS brier_before,
  AVG(p_after) AS mean_pred_after, SUM(y) / SUM(p_after) AS o_to_e_after,
  AVG(POW(y - p_after, 2)) AS brier_after,
  shift AS logit_shift
FROM t;

SELECT * FROM `${WORK}.eval_out_of_time`;
