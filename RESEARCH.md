# Does calibration beat a fixed probability on external data?

On 190 external chest images, calibration improved Brier score from 0.439 to 0.344. A constant 50% prediction scored **0.250**. Lower is better. I would investigate this transfer failure before considering the scores reliable.

![External chest Brier scores were 0.439 raw, 0.344 calibrated and 0.250 for a constant prediction.](finding.svg)

**Reproducible experiment.** Match the seed-42 CNN checkpoint hashes and thresholds in [source reports](reports/models.json) and the external [chest](reports/pneumoniamnist-external.json) and [ultrasound](reports/breastmnist-external.json) reports. Compare saved mean squared probability errors with the raw model and a fixed probability of 0.5. With binary labels that constant always incurs 0.25 squared error. Require strict improvement over both baselines. No fitting or threshold selection uses external labels in this comparison.

| Evaluation units | Raw Brier | Calibrated Brier | Beats both? |
|---|---:|---:|---|
| Chest source, 621 images | 0.2503 | 0.1102 | Yes |
| Chest external, 190 images | 0.4386 | 0.3445 | No |
| Ultrasound source, 133 images | 0.1872 | 0.1317 | Yes |
| Ultrasound external, 1,064 cases | 0.2701 | 0.2395 | Yes |

**Measured failure.** Both external scores improved after calibration, but the chest score remained 0.0945 above the fixed baseline. The external ultrasound score was only 0.0105 below it. Brier score reflects both discrimination and calibration. Aggregate results cannot establish significance, isolate a cause or quantify subgroup harms.

**Architectural decision.** Keep the [source calibration transform frozen](external.py) and report each dataset separately. Checkpoint or denominator disagreement stops the comparison. External evaluation units and label definitions differ. This is research only.

**Next experiment.** With authorized case-level outputs, estimate paired uncertainty by resampling independent cases. Require a positive lower confidence bound for improvement over both baselines on a fresh external split before claiming transfer.

## Reproduce locally

From the repository root with Python 3.12, run the following offline checks. The new study uses only the standard library.

```sh
python3 -B evidence.py
python3 -B -m unittest -v test_evidence
python3 -B figure.py > reproduced.svg
cmp reproduced.svg finding.svg
```

[Source code](evidence.py) · [Saved results](evidence.json) · [Chart generator](figure.py) · [Tests](test_evidence.py)

**Deployment evidence.** Local rescoring of recorded measurements without new inference. The regression suite uses deterministic graders to compare regenerated outputs with the recorded results and chart. A failed comparison requires investigation before replacing either artifact. This AI-assisted follow-up tests the published example. It involves no live patient system, model judge or clinical deployment.
