-- Question: for the same DRG, how much does Medicare's total payment vary across hospitals?
-- Source: real CMS FY2015 inpatient PUF (hospital x DRG rows; cells with <=10 discharges suppressed by CMS).
-- Output: one row per DRG with discharge-weighted mean, hospital-level spread, and P90/P10 ratio.
CREATE OR REPLACE TABLE `${WORK}.drg_price_variation` AS
WITH hosp_drg AS (
  SELECT
    drg_definition,
    LPAD(CAST(provider_id AS STRING), 6, '0') AS provider_id,
    provider_state,
    total_discharges,
    average_total_payments
  FROM `${CMS}.inpatient_charges_2015`
  WHERE total_discharges > 0
),
drg_stats AS (
  SELECT
    drg_definition,
    COUNT(*)                                                     AS n_hospitals,
    SUM(total_discharges)                                        AS discharges,
    SUM(total_discharges * average_total_payments)
      / SUM(total_discharges)                                    AS weighted_mean_payment,
    APPROX_QUANTILES(average_total_payments, 100)[OFFSET(10)]    AS p10_payment,
    APPROX_QUANTILES(average_total_payments, 100)[OFFSET(50)]    AS p50_payment,
    APPROX_QUANTILES(average_total_payments, 100)[OFFSET(90)]    AS p90_payment,
    STDDEV_SAMP(average_total_payments) / AVG(average_total_payments) AS coef_variation
  FROM hosp_drg
  GROUP BY drg_definition
)
SELECT
  *,
  SAFE_DIVIDE(p90_payment, p10_payment)                          AS p90_p10_ratio,
  RANK() OVER (ORDER BY SAFE_DIVIDE(p90_payment, p10_payment) DESC) AS spread_rank,
  discharges / SUM(discharges) OVER ()                           AS share_of_discharges
FROM drg_stats
WHERE n_hospitals >= 100;     -- stable spreads only

-- Quick look
SELECT drg_definition, n_hospitals, ROUND(weighted_mean_payment) AS mean_pay,
       ROUND(p10_payment) AS p10, ROUND(p90_payment) AS p90, ROUND(p90_p10_ratio, 2) AS ratio
FROM `${WORK}.drg_price_variation`
ORDER BY spread_rank
LIMIT 15;
