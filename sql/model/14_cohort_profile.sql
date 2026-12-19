-- Cohort profile for the README and dashboard: size, base rate, and the by-year pattern.
-- SynPUF has fewer claims per person in later years, so readmission rates fall by year.
-- That artifact is why the out-of-time test matters for calibration.
CREATE OR REPLACE TABLE `${WORK}.cohort_profile` AS
SELECT
  dis_year,
  split,
  COUNT(*)                         AS index_stays,
  COUNT(DISTINCT person_id)        AS patients,
  AVG(readmit_30d)                 AS readmit_rate,
  AVG(los_days)                    AS mean_los,
  AVG(age)                         AS mean_age
FROM `${WORK}.model_table`
GROUP BY ROLLUP (dis_year, split)
ORDER BY dis_year, split;

SELECT * FROM `${WORK}.cohort_profile`;
