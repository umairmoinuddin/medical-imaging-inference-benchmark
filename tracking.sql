USE WAREHOUSE HEALTH_EVIDENCE_WH;
USE SCHEMA HEALTH_EVIDENCE_LAB.RESEARCH;
CREATE TABLE IF NOT EXISTS IMAGING_EXPERIMENTS (run_id VARCHAR, dataset VARCHAR, architecture VARCHAR, test_n INT, mean_auc FLOAT, seed_sd FLOAT, raw_brier FLOAT, calibrated_brier FLOAT);
MERGE INTO IMAGING_EXPERIMENTS t USING (
SELECT 'screened_v3' AS run_id,column1 AS dataset,column2 AS architecture,column3 AS test_n,column4 AS mean_auc,column5 AS seed_sd,column6 AS raw_brier,column7 AS calibrated_brier FROM VALUES
('breastmnist','cnn',133,0.849821,0.017856,0.170771,0.126849),
('breastmnist','residual',133,0.864695,0.024420,0.175933,0.126693),
('breastmnist','dense',133,0.878405,0.016968,0.118882,0.116479),
('breastmnist','mbconv',133,0.861649,0.012264,0.168224,0.124834),
('pneumoniamnist','cnn',621,0.965449,0.005930,0.130487,0.106375),
('pneumoniamnist','residual',621,0.961441,0.005195,0.114402,0.126777),
('pneumoniamnist','dense',621,0.961759,0.007499,0.084701,0.114339),
('pneumoniamnist','mbconv',621,0.960592,0.006258,0.085418,0.119397)
) s ON t.run_id=s.run_id AND t.dataset=s.dataset AND t.architecture=s.architecture
WHEN NOT MATCHED THEN INSERT ALL BY NAME;
SELECT dataset, COUNT(*) AS models, MAX(mean_auc) AS best_mean_auc FROM IMAGING_EXPERIMENTS WHERE run_id='screened_v3' GROUP BY dataset;
