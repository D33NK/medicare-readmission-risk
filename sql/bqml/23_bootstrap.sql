-- Patient-clustered Poisson bootstrap of test AUC, both models, and their paired difference.
-- Each replicate gives every patient a Poisson(1) weight (inverse CDF of a hash-based uniform),
-- applied to all of that patient's stays. Weighted AUC per replicate via Mann-Whitney.
CREATE OR REPLACE TABLE `${WORK}.bootstrap_auc` AS
WITH reps AS (SELECT r FROM UNNEST(GENERATE_ARRAY(1, ${N_BOOT})) AS r),
pw AS (
  SELECT r, person_id,
         MOD(ABS(FARM_FINGERPRINT(CONCAT(CAST(person_id AS STRING), '-', CAST(r AS STRING)))), 1000000) / 1e6 AS u
  FROM (SELECT DISTINCT person_id FROM `${WORK}.scored` WHERE split = 'test') CROSS JOIN reps
),
w AS (
  SELECT r, person_id,
         CASE WHEN u < 0.367879 THEN 0 WHEN u < 0.735759 THEN 1 WHEN u < 0.919699 THEN 2
              WHEN u < 0.981012 THEN 3 WHEN u < 0.996340 THEN 4 WHEN u < 0.999406 THEN 5
              WHEN u < 0.999917 THEN 6 ELSE 7 END AS wt
  FROM pw
),
long AS (
  SELECT w.r, 'logistic' AS model, s.y, ROUND(s.p_lr, 6) AS p, w.wt
  FROM `${WORK}.scored` s JOIN w USING (person_id) WHERE s.split = 'test' AND w.wt > 0
  UNION ALL
  SELECT w.r, 'gbm', s.y, ROUND(s.p_gbm, 6), w.wt
  FROM `${WORK}.scored` s JOIN w USING (person_id) WHERE s.split = 'test' AND w.wt > 0
),
by_score AS (
  SELECT r, model, p, SUM(IF(y = 1, wt, 0)) AS pos, SUM(IF(y = 0, wt, 0)) AS neg
  FROM long GROUP BY 1, 2, 3
),
cum AS (
  SELECT *, SUM(neg) OVER (PARTITION BY r, model ORDER BY p
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS neg_below
  FROM by_score
)
SELECT r, model, SUM(pos * (IFNULL(neg_below, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) AS auc
FROM cum GROUP BY 1, 2;

SELECT model,
       APPROX_QUANTILES(auc, 1000)[OFFSET(25)]  AS ci_lo,
       APPROX_QUANTILES(auc, 1000)[OFFSET(975)] AS ci_hi,
       COUNT(*) AS reps
FROM `${WORK}.bootstrap_auc` GROUP BY 1
UNION ALL
SELECT 'gbm_minus_logistic',
       APPROX_QUANTILES(d, 1000)[OFFSET(25)], APPROX_QUANTILES(d, 1000)[OFFSET(975)], COUNT(*)
FROM (SELECT r, SUM(IF(model = 'gbm', auc, -auc)) AS d FROM `${WORK}.bootstrap_auc` GROUP BY r);
