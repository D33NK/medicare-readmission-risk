-- Score valid and test stays with both models; keep the columns evaluation needs.
CREATE OR REPLACE TABLE `${WORK}.scored` AS
WITH lr AS (
  SELECT stay_id,
         (SELECT prob FROM UNNEST(predicted_readmit_30d_probs) WHERE label = 1) AS p_lr
  FROM ML.PREDICT(MODEL `${WORK}.readmit_logreg`,
                  (SELECT * FROM `${WORK}.model_table` WHERE split IN ('valid', 'test')))
),
gbm AS (
  SELECT stay_id,
         (SELECT prob FROM UNNEST(predicted_readmit_30d_probs) WHERE label = 1) AS p_gbm
  FROM ML.PREDICT(MODEL `${WORK}.readmit_gbm`,
                  (SELECT * FROM `${WORK}.model_table` WHERE split IN ('valid', 'test')))
)
SELECT
  m.stay_id, m.person_id, m.split, m.dis_year, m.readmit_30d AS y,
  CASE WHEN m.age < 65 THEN '<65' WHEN m.age < 75 THEN '65-74'
       WHEN m.age < 85 THEN '75-84' ELSE '85+' END AS age_band,
  IF(m.female = 1, 'female', 'male') AS sex,
  lr.p_lr, gbm.p_gbm
FROM `${WORK}.model_table` m
JOIN lr USING (stay_id)
JOIN gbm USING (stay_id);

-- Exact AUC (Mann-Whitney, ties counted as half) for each model on each split.
WITH long AS (
  SELECT split, 'logistic' AS model, y, p_lr AS p FROM `${WORK}.scored`
  UNION ALL
  SELECT split, 'gbm', y, p_gbm FROM `${WORK}.scored`
),
by_score AS (
  SELECT split, model, p, COUNTIF(y = 1) AS pos, COUNTIF(y = 0) AS neg
  FROM long GROUP BY 1, 2, 3
),
cum AS (
  SELECT *, SUM(neg) OVER (PARTITION BY split, model ORDER BY p
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS neg_below
  FROM by_score
)
SELECT split, model,
       SUM(pos * (IFNULL(neg_below, 0) + 0.5 * neg)) / (SUM(pos) * SUM(neg)) AS auc,
       SUM(pos) AS events, SUM(pos) + SUM(neg) AS n
FROM cum GROUP BY 1, 2 ORDER BY 1, 2;
