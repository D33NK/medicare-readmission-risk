-- Step 1: inpatient claims -> episodes.
-- The BigQuery copy of SynPUF has no visit_occurrence table, so inpatient claims are rebuilt
-- from condition_occurrence: every diagnosis row from an inpatient claim has
-- condition_type_concept_id = ${IP_TYPE} and carries the claim's id in visit_occurrence_id,
-- with the claim's from/through dates as condition_start/end_date.
-- Claims that overlap or start within 1 day of the previous discharge are merged into one
-- episode (transfers, interim bills), otherwise a transfer would look like a "readmission".
CREATE OR REPLACE TABLE `${WORK}.inpatient_claims` AS
SELECT
  person_id,
  visit_occurrence_id                                  AS claim_id,
  MIN(${CONDITION_START})                              AS adm_date,
  MAX(COALESCE(${CONDITION_END}, ${CONDITION_START}))  AS dis_date,
  COUNT(*)                                             AS n_dx
FROM `${OMOP}.condition_occurrence`
WHERE condition_type_concept_id = ${IP_TYPE}
GROUP BY person_id, visit_occurrence_id;

CREATE OR REPLACE TABLE `${WORK}.inpatient_episodes` AS
WITH running AS (
  SELECT
    *,
    MAX(dis_date) OVER (PARTITION BY person_id ORDER BY adm_date, dis_date, claim_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_max_dis
  FROM `${WORK}.inpatient_claims`
),
flagged AS (
  SELECT *,
    IF(prev_max_dis IS NULL OR adm_date > DATE_ADD(prev_max_dis, INTERVAL 1 DAY), 1, 0) AS starts_episode
  FROM running
),
numbered AS (
  SELECT *,
    SUM(starts_episode) OVER (PARTITION BY person_id ORDER BY adm_date, dis_date, claim_id
                              ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS episode_num
  FROM flagged
)
SELECT
  person_id,
  episode_num,
  MIN(adm_date) AS adm_date,
  MAX(dis_date) AS dis_date,
  COUNT(*)      AS n_claims
FROM numbered
GROUP BY person_id, episode_num;

-- Sanity check: claims vs episodes.
SELECT
  (SELECT COUNT(*) FROM `${WORK}.inpatient_claims`)   AS claims,
  (SELECT COUNT(*) FROM `${WORK}.inpatient_episodes`) AS episodes,
  (SELECT COUNTIF(n_claims > 1) FROM `${WORK}.inpatient_episodes`) AS merged_episodes;
