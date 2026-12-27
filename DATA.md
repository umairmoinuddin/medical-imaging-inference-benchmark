# Dataset attribution

The downloader uses the [MedMNIST v2 / MedMNIST+ archive](https://zenodo.org/records/10519652) by Jiancheng Yang and colleagues, specifically breastmnist_64.npz and pneumoniamnist_64.npz. Both are described under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the [official metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Credit the authors and retain links with any shared demo or images. No endorsement is implied.

- Yang et al., [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), Scientific Data (2023).
- Al-Dhabyani et al., [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863), Data in Brief (2020).
- Kermany et al., [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010), Cell (2018).
- Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391), ICCV (2017).

Changes include numerical scaling, recoding malignant as the breast target, model training, derived scores and comparison tables. The locally generated viewer embeds the test split, enlarges each image and displays a separate false-color attribution overlay. It is distributed separately from the source package. No synthetic illustration is treated as ground truth.
