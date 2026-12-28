# How well do medical image classifiers travel?

A reproducible medical image inference benchmark with a browser runtime, case-level error inspection and a PyTorch reference implementation. Research only. No clinical use.

![Chest X-ray test image and AUROC of 0.960 on screened and 0.571 on external data](preview.png)

*Research illustration. PneumoniaMNIST 64×64 test image 0, enlarged for display. [Yang et al. and original data credits](DATA.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example image comes from the source dataset.*

I trained four compact architectures across three seeds per task. I then took the screened seed-42 CNN to two external datasets without changing its weights or threshold. Both models lost ranking performance.

| Task | Screened source AUROC | External AUROC | External errors at frozen threshold |
|---|---:|---:|---|
| Breast ultrasound | 0.835 on 133 images | 0.661 on 1,064 BUS-BRA cases | 137 misses and 298 false alarms |
| Pediatric chest X-ray | 0.960 on 621 images | 0.571 on 190 Nigerian images | 24 misses and 56 false alarms |

These comparisons change data sources and sometimes evaluation units or class definitions. They cannot identify a single cause or establish clinical validity. [Methods and data credits](DATA.md) · [All runs](reports/models.json) · [Comparison table](reports/summary.csv) · [Download the offline calibration explorer](reports/Reliability.html)

## My engineering decisions

- **Design** — I designed a transfer test that keeps the model weights and decision threshold fixed when the dataset changes.
- **Implementation** — I implemented [external evaluation](external.py) and compared the frozen CNN with its original benchmark on each task.
- **AI assistance** — I used AI to help implement this independent research benchmark and summarize its limitations.
- **What failed** — The chest X-ray model’s AUROC fell from 0.960 on the screened dataset to 0.571 on the external dataset.
- **Before production** — I’d keep this research-only and require independent validation on representative data from the intended site before considering deployment.

## Does calibration beat a fixed probability on external data?

On 190 external chest images, calibration improved Brier score from 0.439 to 0.344. A constant 50% prediction scored **0.250**. Lower is better. I would investigate this transfer failure before considering the scores reliable.

[![External chest Brier scores were 0.439 raw, 0.344 calibrated and 0.250 for a constant prediction.](finding.svg)](RESEARCH.md)

[Source code](evidence.py) · [Results](evidence.json) · [Regression tests](test_evidence.py) · [Reproduce the experiment](RESEARCH.md)

## Original benchmark

On the BreastMNIST test split, the CNN found 10 more malignant examples than logistic regression and raised 15 more false alarms at their validation-selected thresholds. Its ranking improved while accuracy fell. The browser demo lets you inspect the errors and change the threshold to explore this tradeoff.

## Test results

| 64 × 64 task | Model | AUROC | Sensitivity | Specificity | Accuracy | Missed | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|
| Breast ultrasound | CNN | 0.870 | 78.6% | 75.4% | 76.3% | 9/42 | 28/114 |
| Breast ultrasound | Logistic | 0.827 | 54.8% | 88.6% | 79.5% | 19/42 | 13/114 |
| Pediatric chest X-ray | CNN | 0.971 | 96.4% | 86.3% | 92.6% | 14/390 | 32/234 |
| Pediatric chest X-ray | Logistic | 0.925 | 95.9% | 72.6% | 87.2% | 16/390 | 64/234 |

**Overlap finding.** BreastMNIST test index 76 has exactly the same 64 × 64 pixels as train index 115. The headline results retain the official splits. Removing this test row leaves 155 images, 27 false alarms, 9 misses and CNN AUROC 0.874. This sensitivity check does not remove near duplicates or establish patient-level independence. No exact chest test matches were found against training and validation.

## What changed after removing exact repeats?

A second run kept only the first occurrence of each pixel array in training, validation, then test order. Labels play no role in selection. The [audit records](results/unique) include the original indices and label conflicts. The offline viewer switches between the official and filtered experiments.

| Dataset | Removed from train / validation / test | Remaining test images | CNN AUROC | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| BreastMNIST | 0 / 0 / 1 | 155 | 0.874 | 78.6% | 76.1% |
| PneumoniaMNIST | 18 / 8 / 3 | 621 | 0.971 | 98.2% | 79.5% |

The breast duplicate carries **opposite binary labels**. Its training label is malignant and its test label is normal or benign. We cannot determine which label is correct from this archive.

Eight chest validation images matched training images. Three additional test rows repeated other test images. After filtering and retraining, the chest threshold changed from 0.191 to 0.537. The model missed 7 of 387 positives and raised 48 false alarms among 234 negatives. The original run missed 14 of 390 and raised 32 false alarms. Training inputs, checkpoint, operating threshold and test composition all changed. These runs cannot isolate the effect of any one change.

## Reproduce

Python 3.13 on Apple Silicon CPU was used for the recorded run. Use an isolated environment. The fetch script downloads two public files from Zenodo and checks the published MD5 values. Node is needed only for the final cross-runtime test.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    python fetch.py
    python train.py --run demo
    python train.py --run demo --unique
    python experiment.py screened
    python analysis.py runs/screened
    python -m unittest -v
    node --test test_engine.js
    python export.py --run demo --screened screened
    node check.js

Open Inference.html locally. Run inference on breast test image 0, a missed malignant label in the recorded run. Compare the two predictions. Select the chest X-ray dataset and False alarms to examine 32 mistakes. Threshold changes are exploratory. Reset before comparing to the table. No uploads, account, API keys or Snowflake warehouse are needed.

The source distribution contains the recorded JSON and per-image CSV results. Use fresh names for new runs. Training writes under runs/ and refuses existing experiment directories. The data, weights and generated HTML are excluded from version control. Each CSV contains the zero-based official test index, recoded binary target and uncalibrated scores for the two models. See [data attribution](DATA.md).

## Design

- **Splits.** BreastMNIST uses 546 training, 78 validation and 156 test images. Label 0 is recoded as the target malignant class. The other label combines normal and benign. PneumoniaMNIST uses 4,708 training, 524 validation and 624 test images. Label 1 is the pneumonia target.
- **Baseline.** Logistic regression with balanced class weights uses 16 × 16 average-pooled inputs.
- **CNN.** Three convolution, batch normalization, ReLU and max-pooling blocks feed a fourth convolution with ReLU, global average pooling and a linear head. Training uses weighted binary cross-entropy, AdamW, seed 42 and 12 CPU epochs. Select the highest validation AUROC checkpoint. Choose each decision threshold by maximizing validation sensitivity plus specificity minus one. No test-time tuning was used for reported scores.
- **Browser.** The JavaScript engine runs the selected image through fused convolutions on demand. Aggregate counts use stored PyTorch scores. The regression test compares all 780 browser-engine outputs to PyTorch. All threshold decisions agreed in the recorded run. Maximum absolute score difference was below 0.000001. All 8-bit heat maps matched.
- **Grad-CAM.** The target logit gradient is the linear weight divided by 64 at each spatial location. The browser uses this identity and the Python reference uses autograd. Positive activations are normalized per image. A heat map cannot establish a lesion location, causality or diagnostic validity.

## Limits and provenance

One seed, one fixed public split per task, downsampled images, no calibration study, no external validation and no test on real clinical workflows. The labels are supplied by the dataset. No patient uploads should be used. An independent external cohort, patient-level splits and subgroup audits would be necessary to study generalization.

This AI-assisted implementation is an independent portfolio exercise inspired by medical imaging coursework. No academy code, course checkpoints, customer data or employer infrastructure are included. Synthetic images from the companion Healthcare Evidence Lab were excluded from training and evaluation.

## Similarity screening and uncertainty

The screened study differs from the 12-epoch original. I used eight epochs, seeds 42, 73 and 101, and compact CNN, residual, densely connected and inverted bottleneck networks trained from scratch. Each image was compared to every earlier image in train, validation and test order. I dropped rows above 0.99 Pearson correlation regardless of labels, leaving 516/66/133 ultrasound and 4,690/516/621 chest images. Correlation can reject distinct scans and miss transformed copies. The screening function accepts patient IDs, but the source arrays lack them. Patient independence remains unverified.

The highest three-seed mean AUROCs were 0.878 for dense ultrasound and 0.965 for chest CNN. These are descriptive comparisons on the same test sets. The summary reports sample SD across seeds and 95% percentile intervals for mean AUROC minus logistic AUROC using 4,000 paired, class-stratified image resamples with fixed models. Every ultrasound interval includes zero. All chest intervals exclude zero. The intervals omit training uncertainty, patient clustering and multiple comparison adjustment.

I fitted logistic calibration on validation logits. Lower Brier scores are better. On chest data the CNN improved from 0.130 to 0.106 while the dense network worsened from 0.085 to 0.114. Open reports/Reliability.html locally for bin counts and observed frequencies. The stability test adds 0.03 brightness, clips to range and measures score change, Grad-CAM mean absolute change and peak agreement on active maps. This single perturbation cannot validate localization.

## Reproduce the external evaluation

After the screened run, review [source terms](DATA.md) and place the two original archives in data/ as BUSBRA.zip and nigeria.zip. The latter is NG Pneum Dataset.zip renamed locally. Run `python external.py screened`. The script verifies archive checksums, image counts and checkpoint hashes. It applies the validation calibration to the case mean for BUS-BRA and individual image scores for Nigeria. The results are [ultrasound](reports/breastmnist-external.json) and [chest](reports/pneumoniamnist-external.json). The [training manifest](reports/run.json) records the original environment and source hashes before later CLI and viewer changes.

## Verification and Snowflake

GitHub Actions checks recorded metrics, the screening policy and JavaScript engine. A second job trains a synthetic CNN for one epoch and compares exported scores, decisions and Grad-CAM with PyTorch. Real-image parity runs locally. The six packs contain 2,310 evaluations including repeated images across experiments. No raw images, checkpoints or generated inference page are committed.

[tracking.sql](tracking.sql) registers eight aggregate rows for screened_v3 in Snowflake. It skips existing run, dataset and architecture keys. Adapt the warehouse and schema for your sandbox. Running this optional SQL can consume warehouse credits. All inference and training run locally.
