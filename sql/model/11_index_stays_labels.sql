-- Step 2: index stays and the 30-day readmission label.
-- Index stay: an episode with admission >= index_start (so a full lookback exists),
--   discharge alive, and a full follow-up window left in the data.
-- Label: next episode begins within ${FOLLOWUP_DAYS} days of discharge (all-cause).
-- Post-discharge deaths without readmission stay in the cohort as label 0 and are flagged
-- (competing risk; reported, not modeled).
CREATE OR REPLACE TABLE `${WORK}.index_stays` AS
WITH bounds AS (
  SELECT DATE '2010-12-31' AS data_end   -- last service date in SynPUF (checked: max claim start)
),
eps AS (
  SELECT e.*,
         LEAD(adm_date) OVER (PARTITION BY person_id ORDER BY adm_date) AS next_adm_date
  FROM `${WORK}.inpatient_episodes` e
),
dth AS (
  SELECT person_id, MIN(death_date) AS death_date
  FROM `${OMOP}.death`
  GROUP BY person_id
)
SELECT
  CONCAT(CAST(eps.person_id AS STRING), '-', CAST(eps.episode_num AS STRING)) AS stay_id,
  eps.person_id,
  eps.adm_date,
  eps.dis_date,
  eps.n_claims,
  DATE_DIFF(eps.dis_date, eps.adm_date, DAY)                                   AS los_days,
  DATE_DIFF(eps.next_adm_date, eps.dis_date, DAY)                              AS days_to_next_adm,
  CAST(IFNULL(DATE_DIFF(eps.next_adm_date, eps.dis_date, DAY) <= ${FOLLOWUP_DAYS}, FALSE) AS INT64)
                                                                               AS readmit_30d,
  CAST(IFNULL(dth.death_date BETWEEN DATE_ADD(eps.dis_date, INTERVAL 1 DAY)
                             AND DATE_ADD(eps.dis_date, INTERVAL ${FOLLOWUP_DAYS} DAY), FALSE) AS INT64)
                                                                               AS died_30d
FROM eps
CROSS JOIN bounds b
LEFT JOIN dth USING (person_id)
WHERE eps.adm_date >= DATE '${INDEX_START}'
  AND eps.dis_date <= DATE_SUB(b.data_end, INTERVAL ${FOLLOWUP_DAYS} DAY)
  AND (dth.death_date IS NULL OR dth.death_date > eps.dis_date);   -- alive at discharge
