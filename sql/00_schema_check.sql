-- Run first. Lists tables and columns in the BigQuery copy of SynPUF, and the claim-type
-- codes in condition_occurrence, so config.yaml can be corrected before anything is built.
-- (As of 2026-12-18 the dataset has no visit_occurrence table.)
SELECT table_name, column_name, data_type, ordinal_position
FROM `${OMOP_PROJECT}.${OMOP_DATASET}.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name IN ('person', 'visit_occurrence', 'condition_occurrence',
                     'drug_exposure', 'procedure_occurrence', 'death')
ORDER BY table_name, ordinal_position;

SELECT co.condition_type_concept_id, c.concept_name, COUNT(*) AS n_rows
FROM `${OMOP}.condition_occurrence` co
LEFT JOIN `${OMOP}.concept` c ON c.concept_id = co.condition_type_concept_id
GROUP BY 1, 2
ORDER BY n_rows DESC;
