# Dataset attribution

The downloader uses the [MedMNIST v2 / MedMNIST+ archive](https://zenodo.org/records/10519652) by Jiancheng Yang and colleagues, specifically breastmnist_64.npz and pneumoniamnist_64.npz. Both are described under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the [official metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Credit the authors and retain links with any shared demo or images. No endorsement is implied.

- Yang et al., [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), Scientific Data (2023).
- Al-Dhabyani et al., [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863), Data in Brief (2020).
- Kermany et al., [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010), Cell (2018).
- Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391), ICCV (2017).

Changes include numerical scaling, recoding malignant as the breast target, model training, derived scores and comparison tables. The locally generated viewer embeds the test split, enlarges each image and displays a separate false-color attribution overlay. It is distributed separately from the source package. No synthetic illustration is treated as ground truth.

## External evaluation

- Wilfrido Gómez-Flores, Maria Julia Gregorio-Calas, and Wagner Coelho de Albuquerque Pereira, “[BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems](https://zenodo.org/records/8231412)”, Medical Physics, 2023. Grayscale ultrasound resized to 64 × 64. Image scores averaged by Case. The external comparison uses malignant versus benign labels, whereas the source negative class also includes normal scans.
- [Under-5 pediatric chest radiographs, Nigeria](https://doi.org/10.5281/zenodo.14185822) and [associated study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12459801/). We used folder labels, converted to grayscale, center-cropped to a square and resized with bilinear interpolation. Each file counts once. This can discard peripheral image content.

External images and identifiers remain local. Review each source's terms before reuse.
