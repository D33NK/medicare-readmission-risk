-- In-warehouse gradient-boosted trees (XGBoost under the hood). Hyperparameters fixed in
-- advance, not tuned on test.
CREATE OR REPLACE MODEL `${WORK}.readmit_gbm`
OPTIONS (
  model_type = 'BOOSTED_TREE_CLASSIFIER',
  input_label_cols = ['readmit_30d'],
  data_split_method = 'NO_SPLIT',
  booster_type = 'GBTREE',
  tree_method = 'HIST',
  max_iterations = 150,
  learn_rate = 0.1,
  max_tree_depth = 6,
  min_tree_child_weight = 50,
  subsample = 0.8,
  colsample_bytree = 0.8,
  l2_reg = 1.0,
  enable_global_explain = TRUE
) AS
SELECT * EXCEPT (stay_id, person_id, dis_year, split)
FROM `${WORK}.model_table`
WHERE split = 'train';
