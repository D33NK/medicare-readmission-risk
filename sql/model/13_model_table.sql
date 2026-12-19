-- Step 4: modeling table with a patient-level split.
-- Every stay of a patient lands in the same split (hash of person_id), so the test set
-- measures performance on people the model has never seen. dis_year is kept for the
-- out-of-time check (train <= 2009, test = 2010).
CREATE OR REPLACE TABLE `${WORK}.model_table` AS
WITH base AS (
  SELECT
    i.stay_id,
    i.person_id,
    EXTRACT(YEAR FROM i.dis_date)                                   AS dis_year,
    MOD(ABS(FARM_FINGERPRINT(CAST(i.person_id AS STRING))), 10)     AS bucket,
    i.readmit_30d,
    f.* EXCEPT (stay_id)
  FROM `${WORK}.index_stays` i
  JOIN `${WORK}.features` f USING (stay_id)
)
SELECT
  * EXCEPT (bucket),
  CASE WHEN bucket < 6 THEN 'train' WHEN bucket < 8 THEN 'valid' ELSE 'test' END AS split
FROM base;

-- Leakage guard: no patient may appear in two splits. Must return 0.
SELECT COUNT(*) AS patients_in_multiple_splits
FROM (SELECT person_id FROM `${WORK}.model_table` GROUP BY 1 HAVING COUNT(DISTINCT split) > 1);
