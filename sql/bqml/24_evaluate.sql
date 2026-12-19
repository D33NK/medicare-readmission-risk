-- In-warehouse evaluation script (BigQuery scripting; no DML, so it runs in the sandbox).
--  1. pick the model with the higher exact AUC on VALID
--  2. fit Platt recalibration on VALID by Newton-Raphson: y ~ a + b * logit(p)
--  3. on TEST: exact AUC, AUPRC, Brier, ECE, calibration slope and intercept, O/E,
--     reliability deciles, capture curve, ROC points, subgroups
-- Outputs: eval_params, eval_summary, eval_deciles, eval_capture, eval_roc, eval_subgroups.

DECLARE chosen STRING;
DECLARE a FLOAT64 DEFAULT 0.0;
DECLARE b FLOAT64 DEFAULT 1.0;
DECLARE i INT64 DEFAULT 0;
DECLARE g0 FLOAT64; DECLARE g1 FLOAT64;
DECLARE h00 FLOAT64; DECLARE h01 FLOAT64; DECLARE h11 FLOAT64;
DECLARE c FLOAT64 DEFAULT 0.0;   -- test calibration fit intercept (raw logit scale)
DECLARE d FLOAT64 DEFAULT 1.0;   -- test calibration fit slope (raw logit scale)
DECLARE citl_raw FLOAT64 DEFAULT 0.0;
DECLARE citl_cal FLOAT64 DEFAULT 0.0;

-- 1. model choice on validation (exact Mann-Whitney AUC)
SET chosen = (
  WITH long AS (
    SELECT 'logistic' AS model, y, p_lr AS p FROM `${WORK}.scored` WHERE split = 'valid'
    UNION ALL SELECT 'gbm', y, p_gbm FROM `${WORK}.scored` WHERE split = 'valid'),
  g AS (SELECT model, p, COUNTIF(y = 1) pos, COUNTIF(y = 0) neg FROM long GROUP BY 1, 2),
  cm AS (SELECT *, SUM(neg) OVER (PARTITION BY model ORDER BY p
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) nb FROM g),
  auc AS (SELECT model, SUM(pos * (IFNULL(nb, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) v
          FROM cm GROUP BY model)
  SELECT model FROM auc ORDER BY v DESC LIMIT 1);

CREATE OR REPLACE TABLE `${WORK}.eval_base` AS
SELECT split, dis_year, age_band, sex, person_id, y,
       LN(p / (1 - p)) AS lp
FROM (SELECT *, IF(chosen = 'gbm', p_gbm, p_lr) AS p FROM `${WORK}.scored`);

-- 2. Platt scaling on validation
WHILE i < 10 DO
  SET (g0, g1, h00, h01, h11) = (
    SELECT AS STRUCT SUM(y - mu), SUM((y - mu) * lp), SUM(mu * (1 - mu)),
                     SUM(mu * (1 - mu) * lp), SUM(mu * (1 - mu) * lp * lp)
    FROM (SELECT y, lp, 1 / (1 + EXP(-(a + b * lp))) AS mu
          FROM `${WORK}.eval_base` WHERE split = 'valid'));
  SET (a, b) = (SELECT AS STRUCT
                  a + (h11 * g0 - h01 * g1) / (h00 * h11 - h01 * h01),
                  b + (h00 * g1 - h01 * g0) / (h00 * h11 - h01 * h01));
  SET i = i + 1;
END WHILE;

CREATE OR REPLACE TABLE `${WORK}.eval_test` AS
SELECT *, 1 / (1 + EXP(-lp)) AS p_raw, 1 / (1 + EXP(-(a + b * lp))) AS p_cal
FROM `${WORK}.eval_base` WHERE split = 'test';

-- 3a. calibration slope on test: y ~ c + d * logit(p_raw); slope for p_cal is d / b
SET i = 0;
WHILE i < 10 DO
  SET (g0, g1, h00, h01, h11) = (
    SELECT AS STRUCT SUM(y - mu), SUM((y - mu) * lp), SUM(mu * (1 - mu)),
                     SUM(mu * (1 - mu) * lp), SUM(mu * (1 - mu) * lp * lp)
    FROM (SELECT y, lp, 1 / (1 + EXP(-(c + d * lp))) AS mu FROM `${WORK}.eval_test`));
  SET (c, d) = (SELECT AS STRUCT
                  c + (h11 * g0 - h01 * g1) / (h00 * h11 - h01 * h01),
                  d + (h00 * g1 - h01 * g0) / (h00 * h11 - h01 * h01));
  SET i = i + 1;
END WHILE;

-- 3b. calibration-in-the-large: y ~ offset(logit p) + intercept, for raw and Platt
SET i = 0;
WHILE i < 10 DO
  SET citl_raw = citl_raw + (SELECT (SUM(y) - SUM(mu)) / SUM(mu * (1 - mu))
                             FROM (SELECT y, 1 / (1 + EXP(-(lp + citl_raw))) mu FROM `${WORK}.eval_test`));
  SET citl_cal = citl_cal + (SELECT (SUM(y) - SUM(mu)) / SUM(mu * (1 - mu))
                             FROM (SELECT y, 1 / (1 + EXP(-(a + b * lp + citl_cal))) mu FROM `${WORK}.eval_test`));
  SET i = i + 1;
END WHILE;

CREATE OR REPLACE TABLE `${WORK}.eval_params` AS
SELECT chosen AS chosen_model, a AS platt_a, b AS platt_b,
       d AS cal_slope_raw, d / b AS cal_slope_platt,
       citl_raw AS cal_intercept_raw, citl_cal AS cal_intercept_platt;

-- 3c. summary metrics on test, raw vs Platt (AUC is identical: Platt is monotone)
CREATE OR REPLACE TABLE `${WORK}.eval_summary` AS
WITH long AS (
  SELECT 'raw' AS variant, y, p_raw AS p FROM `${WORK}.eval_test`
  UNION ALL SELECT 'platt', y, p_cal FROM `${WORK}.eval_test`
),
base AS (
  SELECT variant, COUNT(*) n, SUM(y) events, AVG(y) base_rate, AVG(p) mean_pred,
         SUM(y) / SUM(p) o_to_e, AVG(POW(y - p, 2)) brier
  FROM long GROUP BY variant
),
g AS (SELECT variant, p, COUNTIF(y = 1) pos, COUNTIF(y = 0) neg FROM long GROUP BY 1, 2),
cm AS (
  SELECT *, SUM(neg) OVER (PARTITION BY variant ORDER BY p
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) nb,
         SUM(pos) OVER (PARTITION BY variant ORDER BY p DESC) cum_pos,
         SUM(pos + neg) OVER (PARTITION BY variant ORDER BY p DESC) cum_n,
         SUM(pos) OVER (PARTITION BY variant) tot_pos
  FROM g
),
rank_metrics AS (
  SELECT variant,
         SUM(pos * (IFNULL(nb, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) AS auc,
         SUM(pos / tot_pos * cum_pos / cum_n) AS auprc
  FROM cm GROUP BY variant
),
dec AS (
  SELECT variant, NTILE(10) OVER (PARTITION BY variant ORDER BY p) AS bin, y, p FROM long
),
ece AS (
  SELECT variant, SUM(n * ABS(obs - pred)) / SUM(n) AS ece
  FROM (SELECT variant, bin, COUNT(*) n, AVG(y) obs, AVG(p) pred FROM dec GROUP BY 1, 2)
  GROUP BY variant
)
SELECT base.*, 1 - brier / (base_rate * (1 - base_rate)) AS brier_skill,
       rank_metrics.auc, rank_metrics.auprc, ece.ece
FROM base JOIN rank_metrics USING (variant) JOIN ece USING (variant);

-- 3d. reliability deciles (bins on p_cal, which orders identically to p_raw)
CREATE OR REPLACE TABLE `${WORK}.eval_deciles` AS
SELECT bin, COUNT(*) AS n, AVG(p_cal) AS mean_pred_platt, AVG(p_raw) AS mean_pred_raw, AVG(y) AS observed
FROM (SELECT *, NTILE(10) OVER (ORDER BY p_cal) AS bin FROM `${WORK}.eval_test`)
GROUP BY bin;

-- 3e. capture curve: flag the top k% by risk
CREATE OR REPLACE TABLE `${WORK}.eval_capture` AS
WITH ranked AS (
  SELECT y, ROW_NUMBER() OVER (ORDER BY p_cal DESC, person_id) AS rk,
         COUNT(*) OVER () AS n_all, SUM(y) OVER () AS events_all
  FROM `${WORK}.eval_test`
),
cum AS (SELECT rk, n_all, events_all, SUM(y) OVER (ORDER BY rk) AS hits FROM ranked),
fr AS (SELECT f / 100 AS top_frac FROM UNNEST(GENERATE_ARRAY(1, 50)) AS f)
SELECT fr.top_frac, cum.rk AS n_flagged, cum.hits / cum.rk AS precision,
       cum.hits / cum.events_all AS recall,
       (cum.hits / cum.rk) / (cum.events_all / cum.n_all) AS lift
FROM fr JOIN cum ON cum.rk = CAST(ROUND(fr.top_frac * cum.n_all) AS INT64)
ORDER BY top_frac;

-- 3f. ROC points at 100 risk-percentile thresholds
CREATE OR REPLACE TABLE `${WORK}.eval_roc` AS
WITH t AS (SELECT y, NTILE(100) OVER (ORDER BY p_cal DESC) AS q FROM `${WORK}.eval_test`),
g AS (SELECT q, COUNTIF(y = 1) pos, COUNTIF(y = 0) neg FROM t GROUP BY q)
SELECT q,
       SUM(neg) OVER (ORDER BY q) / SUM(neg) OVER () AS fpr,
       SUM(pos) OVER (ORDER BY q) / SUM(pos) OVER () AS tpr
FROM g ORDER BY q;

-- 3g. subgroups: AUC and observed/expected after Platt
CREATE OR REPLACE TABLE `${WORK}.eval_subgroups` AS
WITH long AS (
  SELECT 'age_band' AS grp, age_band AS level, y, p_cal FROM `${WORK}.eval_test`
  UNION ALL SELECT 'sex', sex, y, p_cal FROM `${WORK}.eval_test`
  UNION ALL SELECT 'dis_year', CAST(dis_year AS STRING), y, p_cal FROM `${WORK}.eval_test`
),
g AS (SELECT grp, level, p_cal, COUNTIF(y = 1) pos, COUNTIF(y = 0) neg FROM long GROUP BY 1, 2, 3),
cm AS (SELECT *, SUM(neg) OVER (PARTITION BY grp, level ORDER BY p_cal
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) nb FROM g),
auc AS (SELECT grp, level, SUM(pos * (IFNULL(nb, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) AS auc
        FROM cm GROUP BY 1, 2),
oe AS (SELECT grp, level, COUNT(*) n, AVG(y) base_rate, SUM(y) / SUM(p_cal) o_to_e
       FROM long GROUP BY 1, 2)
SELECT oe.*, auc.auc FROM oe JOIN auc USING (grp, level) ORDER BY grp, level;

SELECT * FROM `${WORK}.eval_params`;
