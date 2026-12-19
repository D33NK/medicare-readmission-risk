-- Step 3: features, all measured at or before discharge (the moment a care team would act).
-- Utilization and drugs: lookback window ending the day before admission.
-- Diagnoses: lookback through discharge (index-stay diagnoses are coded by discharge).
-- Nothing after dis_date is allowed in this file.
-- Utilization comes from condition_occurrence claim types, because the BigQuery copy of
-- SynPUF has no visit_occurrence table: outpatient and carrier claims share one type code,
-- so they are counted together as days with any non-inpatient claim.
CREATE OR REPLACE TABLE `${WORK}.features` AS
WITH s AS (
  SELECT stay_id, person_id, adm_date, dis_date, los_days, n_claims
  FROM `${WORK}.index_stays`
),
demo AS (
  SELECT
    s.stay_id,
    EXTRACT(YEAR FROM s.adm_date) - p.year_of_birth       AS age,
    CAST(p.gender_concept_id = 8532 AS INT64)             AS female,
    CAST(p.race_concept_id AS STRING)                     AS race_concept
  FROM s
  JOIN `${OMOP}.person` p USING (person_id)
),
prior_ip AS (
  SELECT
    s.stay_id,
    COUNT(*)                                                       AS prior_ip_claims,
    MIN(GREATEST(DATE_DIFF(s.adm_date, c.dis_date, DAY), 0))       AS days_since_last_ip
  FROM s
  JOIN `${WORK}.inpatient_claims` c
    ON c.person_id = s.person_id
   AND c.adm_date >= DATE_SUB(s.adm_date, INTERVAL ${LOOKBACK_DAYS} DAY)
   AND c.adm_date <  s.adm_date
  GROUP BY s.stay_id
),
dx AS (
  -- One pass over condition_occurrence for diagnoses and outpatient utilization.
  -- ICD-9-CM source codes (no decimal point), Elixhauser-style groupings, simplified.
  SELECT
    s.stay_id,
    COUNT(DISTINCT IF(c.condition_type_concept_id = ${OP_TYPE} AND c.${CONDITION_START} < s.adm_date,
                      c.${CONDITION_START}, NULL))                                 AS prior_op_days,
    COUNT(DISTINCT IF(c.condition_type_concept_id = ${OP_TYPE} AND c.${CONDITION_START} < s.adm_date,
                      c.visit_occurrence_id, NULL))                                AS prior_op_claims,
    COUNT(DISTINCT c.condition_concept_id)                                         AS n_distinct_dx,
    COUNT(DISTINCT IF(c.${CONDITION_START} >= s.adm_date, c.condition_concept_id, NULL)) AS n_dx_index_stay,
    MAX(CAST(STARTS_WITH(c.condition_source_value, '428') AS INT64))               AS dx_chf,
    MAX(CAST(STARTS_WITH(c.condition_source_value, '250') AS INT64))               AS dx_diabetes,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^49[0-6]') AS INT64))     AS dx_copd,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^58[56]') AS INT64))      AS dx_ckd,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^41[0-4]') AS INT64))     AS dx_ihd,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^43[0-8]') AS INT64))     AS dx_stroke,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^40[1-5]') AS INT64))     AS dx_htn,
    MAX(CAST(STARTS_WITH(c.condition_source_value, '42731') AS INT64))             AS dx_afib,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^(1[4-9][0-9]|20[0-8])') AS INT64)) AS dx_cancer,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^(2962|2963|311)') AS INT64))       AS dx_depression,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^(290|3310)') AS INT64))            AS dx_dementia,
    MAX(CAST(REGEXP_CONTAINS(c.condition_source_value, r'^(038|99591|99592)') AS INT64))     AS dx_sepsis
  FROM s
  JOIN `${OMOP}.condition_occurrence` c
    ON c.person_id = s.person_id
   AND c.${CONDITION_START} >= DATE_SUB(s.adm_date, INTERVAL ${LOOKBACK_DAYS} DAY)
   AND c.${CONDITION_START} <= s.dis_date
  GROUP BY s.stay_id
),
rx AS (
  SELECT
    s.stay_id,
    COUNT(*)                              AS n_rx_fills,
    COUNT(DISTINCT d.drug_concept_id)     AS n_distinct_drugs
  FROM s
  JOIN `${OMOP}.drug_exposure` d
    ON d.person_id = s.person_id
   AND d.${DRUG_START} >= DATE_SUB(s.adm_date, INTERVAL ${LOOKBACK_DAYS} DAY)
   AND d.${DRUG_START} <  s.adm_date
  GROUP BY s.stay_id
),
px AS (
  SELECT
    s.stay_id,
    COUNT(DISTINCT p.procedure_concept_id) AS n_procedures_index_stay
  FROM s
  JOIN `${OMOP}.procedure_occurrence` p
    ON p.person_id = s.person_id
   AND p.${PROCEDURE_DATE} BETWEEN s.adm_date AND s.dis_date
  GROUP BY s.stay_id
)
SELECT
  s.stay_id,
  s.los_days,
  s.n_claims                               AS n_claims_index_stay,
  demo.age, demo.female, demo.race_concept,
  IFNULL(prior_ip.prior_ip_claims, 0)      AS prior_ip_claims,
  prior_ip.days_since_last_ip,             -- NULL = no inpatient claim in lookback
  IFNULL(dx.prior_op_days, 0)              AS prior_op_days,
  IFNULL(dx.prior_op_claims, 0)            AS prior_op_claims,
  IFNULL(dx.n_distinct_dx, 0)              AS n_distinct_dx,
  IFNULL(dx.n_dx_index_stay, 0)            AS n_dx_index_stay,
  IFNULL(dx.dx_chf, 0) AS dx_chf, IFNULL(dx.dx_diabetes, 0) AS dx_diabetes,
  IFNULL(dx.dx_copd, 0) AS dx_copd, IFNULL(dx.dx_ckd, 0) AS dx_ckd,
  IFNULL(dx.dx_ihd, 0) AS dx_ihd, IFNULL(dx.dx_stroke, 0) AS dx_stroke,
  IFNULL(dx.dx_htn, 0) AS dx_htn, IFNULL(dx.dx_afib, 0) AS dx_afib,
  IFNULL(dx.dx_cancer, 0) AS dx_cancer, IFNULL(dx.dx_depression, 0) AS dx_depression,
  IFNULL(dx.dx_dementia, 0) AS dx_dementia, IFNULL(dx.dx_sepsis, 0) AS dx_sepsis,
  IFNULL(rx.n_rx_fills, 0)                 AS n_rx_fills,
  IFNULL(rx.n_distinct_drugs, 0)           AS n_distinct_drugs,
  IFNULL(px.n_procedures_index_stay, 0)    AS n_procedures_index_stay
FROM s
LEFT JOIN demo     USING (stay_id)
LEFT JOIN prior_ip USING (stay_id)
LEFT JOIN dx       USING (stay_id)
LEFT JOIN rx       USING (stay_id)
LEFT JOIN px       USING (stay_id);
