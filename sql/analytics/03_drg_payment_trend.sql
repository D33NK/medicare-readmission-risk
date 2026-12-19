-- Question: how fast did payments grow 2011-2015 for DRGs present in every year?
-- Note: FY2011-2013 PUFs include only the top 100 DRGs, so the panel is restricted to those.
CREATE OR REPLACE TABLE `${WORK}.drg_payment_trend` AS
WITH yearly AS (
  SELECT
    CAST(_TABLE_SUFFIX AS INT64) AS fiscal_year,
    drg_definition,
    SUM(total_discharges)        AS discharges,
    SUM(total_discharges * average_total_payments) / SUM(total_discharges) AS mean_payment
  FROM `${CMS}.inpatient_charges_*`
  WHERE _TABLE_SUFFIX BETWEEN '2011' AND '2015'
  GROUP BY 1, 2
),
balanced AS (
  SELECT drg_definition FROM yearly GROUP BY 1 HAVING COUNT(DISTINCT fiscal_year) = 5
)
SELECT
  y.*,
  SAFE_DIVIDE(y.mean_payment, LAG(y.mean_payment) OVER w) - 1 AS yoy_growth,
  SAFE_DIVIDE(y.mean_payment, FIRST_VALUE(y.mean_payment) OVER w) - 1 AS growth_since_2011
FROM yearly y
JOIN balanced USING (drg_definition)
WINDOW w AS (PARTITION BY y.drg_definition ORDER BY y.fiscal_year);
