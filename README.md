# When a better ranking produces more false alarms

A reproducible medical image inference benchmark with a browser runtime, case-level error inspection and a PyTorch reference implementation. Research only. No clinical use.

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

A second run kept only the first occurrence of each pixel array in training, validation, then test order. Labels play no role in selection. The [audit records](results/unique) include the original indices and label conflicts. The offline viewer retains the official splits.

| Dataset | Removed from train / validation / test | Remaining test images | CNN AUROC | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| BreastMNIST | 0 / 0 / 1 | 155 | 0.874 | 78.6% | 76.1% |
| PneumoniaMNIST | 18 / 8 / 3 | 621 | 0.971 | 98.2% | 79.5% |

The breast duplicate carries **opposite binary labels**. Its training label is malignant and its test label is normal or benign. We cannot determine which label is correct from this archive.

Eight chest validation images matched training images. Three additional test rows repeated other test images. After filtering and retraining, the chest threshold changed from 0.191 to 0.537. The model missed 7 of 387 positives and raised 48 false alarms among 234 negatives. The original run missed 14 of 390 and raised 32 false alarms. Training inputs, checkpoint, operating threshold and test composition all changed. These runs cannot isolate the effect of any one change.

## Reproduce

Python 3.13 on Apple Silicon CPU was used for the recorded run. Use an isolated environment. The first step downloads two public files from Zenodo and checks the published MD5 values. Node is needed only for the final cross-runtime test.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    python fetch.py
    python train.py
    python train.py --unique
    python -m unittest -v
    node --test test_engine.js
    python export.py
    node check.js

Open Inference.html locally. Run inference on breast test image 0, a missed malignant label in the recorded run. Compare the two predictions. Select the chest X-ray dataset and False alarms to examine 32 mistakes. Threshold changes are exploratory. Reset before comparing to the table. No uploads, account, API keys or Snowflake warehouse are needed.

The source distribution contains the recorded JSON and per-image CSV results. Training overwrites those results in the working copy. The data, weights and generated HTML are excluded from version control. Each CSV contains the zero-based official test index, recoded binary target and uncalibrated scores for the two models. See [data attribution](DATA.md).

## Design

- **Splits.** BreastMNIST uses 546 training, 78 validation and 156 test images. Label 0 is recoded as the target malignant class. The other label combines normal and benign. PneumoniaMNIST uses 4,708 training, 524 validation and 624 test images. Label 1 is the pneumonia target.
- **Baseline.** Logistic regression with balanced class weights uses 16 × 16 average-pooled inputs.
- **CNN.** Three convolution, batch normalization, ReLU and max-pooling blocks feed a fourth convolution with ReLU, global average pooling and a linear head. Training uses weighted binary cross-entropy, AdamW, seed 42 and 12 CPU epochs. Select the highest validation AUROC checkpoint. Choose each decision threshold by maximizing validation sensitivity plus specificity minus one. No test-time tuning was used for reported scores.
- **Browser.** The JavaScript engine runs the selected image through fused convolutions on demand. Aggregate counts use stored PyTorch scores. The regression test compares all 780 browser-engine outputs to PyTorch. All threshold decisions agreed in the recorded run. Maximum absolute score difference was below 0.000001. All 8-bit heat maps matched.
- **Grad-CAM.** The target logit gradient is the linear weight divided by 64 at each spatial location. The browser uses this identity and the Python reference uses autograd. Positive activations are normalized per image. A heat map cannot establish a lesion location, causality or diagnostic validity.

## Limits and provenance

One seed, one fixed public split per task, downsampled images, no calibration study, no external validation and no test on real clinical workflows. The labels are supplied by the dataset. No patient uploads should be used. An independent external cohort, patient-level splits and subgroup audits would be necessary to study generalization.

This AI-assisted implementation is an independent portfolio exercise inspired by medical imaging coursework. No academy code, course checkpoints, customer data or employer infrastructure are included. Synthetic images from the companion Healthcare Evidence Lab were excluded from training and evaluation.

## Continuous checks

GitHub Actions runs five Python tests and three JavaScript tests without downloading medical images. The checks recompute metrics from the recorded CSV files and exercise the duplicate policy and inference engine. Training, direct checks of the source images and the 780-case parity test run locally. The generated HTML embeds test images, so it stays outside this source repository.
