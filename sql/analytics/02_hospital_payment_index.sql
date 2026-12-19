-- Question: which hospitals are paid more than their case mix predicts, and does that line up
-- with CMS's readmission measures (better vs worse than national)?
-- Method: indirect standardization. Expected payment = sum over the hospital's DRGs of
-- discharges x national DRG mean. Index = actual / expected (1.00 = paid like the national average).
CREATE OR REPLACE TABLE `${WORK}.hospital_payment_index` AS
WITH national AS (
  SELECT drg_definition,
         SUM(total_discharges * average_total_payments) / SUM(total_discharges) AS natl_mean
  FROM `${CMS}.inpatient_charges_2015`
  GROUP BY drg_definition
),
hosp AS (
  SELECT
    -- The charges file drops leading zeros from some CCNs (10019 vs 010019); pad to 6.
    LPAD(CAST(ic.provider_id AS STRING), 6, '0')           AS provider_id,
    ANY_VALUE(ic.provider_name)                            AS provider_name,
    ANY_VALUE(ic.provider_state)                           AS state,
    SUM(ic.total_discharges)                               AS discharges,
    COUNT(DISTINCT ic.drg_definition)                      AS n_drgs,
    SUM(ic.total_discharges * ic.average_total_payments)   AS actual_payments,
    SUM(ic.total_discharges * n.natl_mean)                 AS expected_payments
  FROM `${CMS}.inpatient_charges_2015` ic
  JOIN national n USING (drg_definition)
  GROUP BY 1
),
info AS (
  SELECT LPAD(CAST(provider_id AS STRING), 6, '0') AS provider_id,
         hospital_type,
         hospital_ownership,
         -- The BigQuery copy has counts of readmission measures better/worse than national,
         -- not a single comparison field, so the category is derived from them.
         CASE
           WHEN SAFE_CAST(readmission_measures_worse_count AS INT64) IS NULL
            AND SAFE_CAST(readmission_measures_better_count AS INT64) IS NULL THEN 'Not available'
           WHEN IFNULL(SAFE_CAST(readmission_measures_worse_count AS INT64), 0)
              > IFNULL(SAFE_CAST(readmission_measures_better_count AS INT64), 0) THEN 'Worse on more measures'
           WHEN IFNULL(SAFE_CAST(readmission_measures_better_count AS INT64), 0)
              > IFNULL(SAFE_CAST(readmission_measures_worse_count AS INT64), 0) THEN 'Better on more measures'
           ELSE 'No different'
         END AS readmission_national_comparison,
         SAFE_CAST(NULLIF(hospital_overall_rating, 'Not Available') AS INT64) AS overall_rating
  FROM `${CMS}.hospital_general_info`
)
SELECT
  h.*,
  SAFE_DIVIDE(h.actual_payments, h.expected_payments)                          AS payment_index,
  PERCENT_RANK() OVER (PARTITION BY h.state
                       ORDER BY SAFE_DIVIDE(h.actual_payments, h.expected_payments)) AS pct_rank_in_state,
  i.hospital_type, i.hospital_ownership, i.readmission_national_comparison, i.overall_rating
FROM hosp h
LEFT JOIN info i USING (provider_id)
WHERE h.discharges >= 200;

-- Does payment intensity differ by CMS readmission category?
SELECT readmission_national_comparison,
       COUNT(*)                               AS hospitals,
       ROUND(AVG(payment_index), 3)           AS mean_index,
       ROUND(APPROX_QUANTILES(payment_index, 4)[OFFSET(2)], 3) AS median_index
FROM `${WORK}.hospital_payment_index`
GROUP BY 1
ORDER BY hospitals DESC;
