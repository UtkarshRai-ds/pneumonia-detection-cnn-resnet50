# Pneumonia Detection with a CNN (ResNet50)

A deep learning model that reads a child's chest X-ray and predicts whether it shows pneumonia, built with transfer learning on a pre-trained ResNet50 network..



## Project Overview

**The problem.** Diagnosing pneumonia from a chest X-ray depends on a radiologist reading every scan. Where radiologists are scarce, that creates delays, and early detection is what improves patient outcomes and keeps treatment costs down.

**The question.** Can a model sort X-rays fast enough to flag likely pneumonia cases, so specialists review those first?

**Intended user.** A hospital radiology team using the model as a screening aid: it highlights scans, the doctor makes the diagnosis. The project was a research exercise and was never deployed.

**The data.** 5,863 chest X-rays of children aged one to five from Guangzhou Women and Children's Medical Center, labelled *Normal* or *Pneumonia*. Poor-quality scans were removed, two expert physicians graded every diagnosis, and a third expert checked the evaluation set.

**The output.** A score between 0 and 1 for each X-ray. Above 0.5, the image is classed as pneumonia.

**Key design decision: transfer learning.** Training a deep network from scratch normally needs far more than 5,000 images. Instead, I started from ResNet50, a 50-layer network already trained on over a million everyday photos, so it already recognises edges, textures and shapes. I kept those layers frozen and trained only a small new decision layer on top: 2.1 million of the model's 29.9 million parameters.

Sample X-rays from both classes: [`figures/sample\_xrays.png`](figures/sample_xrays.png)



## Pipeline

```
 Kaggle dataset ── train/ folder (5,236 images)
        │
        ▼
 Resize to 224×224  ──►  Label: PNEUMONIA = 1, NORMAL = 0
        │
        ▼
 Random 80 / 20 split ───────────────────────────┐
        │ 4,188 images                            │ 1,048 images
        ▼                                         ▼
 Scale pixels to 0–1                        Hold-out test set
        │                                         │
        ▼                                         │
 ┌──────────────────────────────────────────┐     │
 │ ResNet50, ImageNet weights   (frozen)     │     │
 │ Global Average Pooling                    │     │
 │ Dense 1024, ReLU             (trained)    │     │
 │ Dense 1, Sigmoid → P(pneumonia)           │     │
 └──────────────────────────────────────────┘     │
        │ Adam · binary cross-entropy             │
        │ 19 epochs · batch 64 · 20% validation   │
        ▼                                         ▼
 Trained model ──────────────────────────► Accuracy · Precision · Recall · F1
```



## Results

|Model|Evaluated on|Accuracy|Precision|Recall|F1|
|-|-|-|-|-|-|
|ResNet50 (frozen) + Dense head|1,048 images: a random 20% of `train/`|**91.3%**|93.1%|95.1%|94.1%|

What the numbers mean in plain terms:

* **Recall 95.1%:** of every 100 children in the test set who really had pneumonia, the model caught about 95. In screening, this is the number that matters most, because a missed case goes untreated.
* **Precision 93.1%:** of every 100 X-rays the model flagged as pneumonia, about 93 were right. The rest are false alarms a doctor would clear.
* Validation accuracy reached 92.5% by the final epoch. I report the test figure as the headline because it is the final, separate check.

Training curves: [`figures/accuracy\_curve.png`](figures/accuracy_curve.png) · [`figures/loss\_curve.png`](figures/loss_curve.png)



## Key Decisions \& Lessons

* **Transfer learning to work with limited data.** About 5,000 X-rays is far too few to train a deep network from scratch, so I reused ResNet50's pre-trained layers and trained only 2.1M of its 29.9M parameters. Over 19 epochs, training accuracy rose from 67.7% to 91.3%, validation accuracy from 83.3% to 92.5%, and validation loss fell from 0.47 to 0.19. On the held-out test set, the model reached 91.3% accuracy and 95.1% recall.
* **ResNet50 to catch subtle patterns.** Early pneumonia shows up as faint haziness on the lungs. ResNet50's 50 layers and skip connections (shortcuts that keep the learning signal strong in very deep networks) help it pick up fine detail that shallower networks miss.
* **Built my own validation set.** The dataset's `val` folder held only 16 images, too few to trust. I held back 20% of the training images instead and tracked both curves every epoch; they improved together, with no widening gap between them.
* **Judged the model on recall, not just accuracy.** In screening, a missed case costs the most. Recall of 95.1% means the model caught about 95 of every 100 pneumonia cases, and precision of 93.1% kept false alarms low.
* **Next step: split by patient.** Some children have more than one X-ray in the dataset, so a random split can put the same child in both training and test. Splitting by patient, and testing on the dataset's separate `test` folder, would measure performance on truly new patients.



## Tech Stack

|Tool|Purpose|
|-|-|
|Python 3|Project language|
|TensorFlow / Keras|Building and training the model|
|ResNet50 (ImageNet weights)|Pre-trained image feature extractor|
|scikit-learn|Train/test split; precision, recall, F1|
|NumPy|Image arrays and normalisation|
|Matplotlib|Sample images and training curves|
|Google Colab (T4 GPU) + Google Drive|Compute and dataset storage|



## Setup \& How to Run

**Option A — Google Colab (as built)**

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
2. Upload the `train`, `test` and `val` folders to Google Drive under `MyDrive/CHEST X-RAY/`.
3. Open `notebook/pneumonia\_detection\_resnet50.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**.

**Option B — Local**

```bash
git clone https://github.com/UtkarshRai-ds/pneumonia-detection-cnn-resnet50.git
cd pneumonia-detection-cnn-resnet50
python -m venv .venv \&\& source .venv/bin/activate
pip install -r requirements.txt

# needs a Kaggle API token: https://www.kaggle.com/docs/api
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```

Then skip the two Google Drive cells and replace `/content/drive/MyDrive/CHEST X-RAY` with `data/chest\_xray` in the path cells. The notebook loads every image into memory, so allow roughly 8 GB of RAM.



## File Structure

```
pneumonia-detection-cnn-resnet50/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebook/
│   └── pneumonia\_detection\_resnet50.ipynb
└── figures/
    ├── sample\_xrays.png
    ├── accuracy\_curve.png
    └── loss\_curve.png
```

The dataset is not stored in this repository; download it from Kaggle as shown above.



## Dataset Credit

Kermany, D., Zhang, K. and Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, v2. https://doi.org/10.17632/rscbjbr9sj.2 — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Kermany, D. S. et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131. https://doi.org/10.1016/j.cell.2018.02.010

Kaggle version prepared by Paul Mooney: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

