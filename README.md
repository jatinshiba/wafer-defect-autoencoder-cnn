# Wafer Defect Pattern Recognition with an AutoEncoder-CNN

A deep-learning project that looks at the map of failed chips on a silicon wafer and names the type of defect.

When something goes wrong in a chip factory, the failed chips often form a shape such as a ring, a patch or a scratch. Each shape points to a different fault. This project recognises that shape automatically, using real factory data.

It can:

- Recognise 8 defect patterns: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random and Scratch
- Tell defective wafers from wafers with no pattern
- Learn wafer shapes from unlabelled wafers with an autoencoder
- Stay steady when the wafer map is noisy
- Show which part of the wafer led to the answer

![Three real wafers for each defect pattern](results/figures/defect_classes.png)

*Real test wafers, three per pattern. Grey = working chip, orange = failed chip.*

---

## 📊 Results

Tested on production batches that the model never saw in training.

| Task | Test wafers | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 8 defect patterns (mean of 3 runs) | 3,828 | **93.3%** | 89.6% | 89.4% | 89.3% |
| 8 patterns + "no pattern" (1 run) | 25,355 | **97.4%** | 90.9% | 82.1% | 85.9% |

Precision, recall and F1 are macro averages, so rare patterns count as much as common ones. About 85% of the wafers in the second test have no pattern, so always answering "no pattern" would already score 84.9%.

---

## 🚀 Features

- Denoising autoencoder trained on 47,863 wafers without using any label
- CNN classifier that starts from the autoencoder's encoder (557,560 weights)
- Augmentation: rotation, flips, shift, shear and random chip-flip noise
- Class-weighted loss for rare patterns
- Bayesian hyperparameter tuning with Optuna (24 trials, 8 settings)
- Train/test split by production batch, to prevent data leakage
- Safe loader for the old dataset file, which current pandas cannot open
- 14 automatic tests that need no data

---

## 🏗️ Architecture

![Steps of the project](docs/images/steps.png)

![Shape of the network](docs/images/network.png)

---

## 📁 Project Structure

```
wafer-defect-autoencoder-cnn/
│
├── configs/default.yaml              # All settings in one place
├── src/waferae/
│   ├── data.py                       # Safe loading, cleaning, split by batch
│   ├── augment.py                    # Resizing, rotation, noise
│   ├── models.py                     # Autoencoder and CNN
│   ├── engine.py                     # Training loops and scores
│   ├── baseline.py                   # 26 hand-made features for the random forest
│   └── setup.py                      # Shared start-up code
├── scripts/
│   ├── 01_prepare_data.py            # Check the data, make the splits
│   ├── 02_pretrain_autoencoder.py    # Learn shapes without labels
│   ├── 03_tune_hyperparameters.py    # Bayesian search
│   ├── 04_train_classifiers.py       # Train the CNN and the comparison models
│   ├── 05_evaluate.py                # Baselines and noise test
│   ├── 06_figures.py                 # Draw the figures
│   └── predict.py                    # Classify one wafer
├── models/                           # Trained weights
├── examples/                         # Four real wafers to try
├── results/                          # Scores (JSON) and figures
├── notebooks/run_on_colab.ipynb      # Run everything on a free GPU
├── tests/
└── requirements.txt
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/jatinshiba/wafer-defect-autoencoder-cnn.git
cd wafer-defect-autoencoder-cnn
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Try the trained model (no dataset needed)

```bash
python scripts/predict.py examples/scratch.csv
```

Output:

```
examples/scratch.csv: Scratch (87.8%)   next: Loc 9.9%, Center 0.6%   yield 75.8%
```

### 5. Run the tests

```bash
python -m pytest -q
```

---

## 🔁 Train It from Scratch

Download `LSWMD.pkl` (about 2 GB) from [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), put it in `data/raw/`, then run:

```bash
python scripts/01_prepare_data.py --raw data/raw/LSWMD.pkl
python scripts/02_pretrain_autoencoder.py
python scripts/03_tune_hyperparameters.py
python scripts/04_train_classifiers.py --runs main scratch no_noise --seeds 0 1 2
python scripts/04_train_classifiers.py --runs cleaned random_split nine_class nine_class_random
python scripts/04_train_classifiers.py --runs main scratch --seeds 0 1 2 --labels 0.02
python scripts/04_train_classifiers.py --runs main scratch --seeds 0 1 2 --labels 0.1
python scripts/05_evaluate.py
python scripts/06_figures.py
```

Add `--size 224` to every script for 224 × 224 inputs (needs a GPU). `notebooks/run_on_colab.ipynb` runs all the steps on Google Colab; it has not been tested yet.

---

## 🔬 How It Works

1. Each wafer map is resized to 64 × 64 with three layers: no chip, working chip, failed chip
2. The autoencoder gets a noisy map and learns to rebuild the clean one through only 128 numbers
3. Bayesian tuning picks the learning rate, dropout, noise level and other settings
4. The encoder becomes the front half of the CNN, which then learns the defect names
5. The version with the best validation score is tested on unseen production batches

**What the autoencoder keeps and what it drops**

![Autoencoder input and output](results/figures/autoencoder_denoising.png)

**Where the model looked before answering**

![Evidence maps](results/figures/evidence.png)

---

## 🧪 What I Compared

All on the same 3,828 test wafers with the 8 patterns.

| Method | Accuracy | What it shows |
| --- | --- | --- |
| **AutoEncoder + CNN** | 93.3% | The main model |
| Same CNN without the autoencoder | 93.4% | Pretraining did not raise the accuracy |
| Random forest on 26 hand-made features | 92.9% | A simple method comes close |
| Clean the map first, then classify | 90.3% | Cleaning also blurs thin scratches |
| Linear classifier on the autoencoder's 128 numbers | 79% | The unsupervised code does hold useful shapes |

With 15% of the chips flipped at random, accuracy is 84.0% when trained with noise and 79.8% without.

![Accuracy on noisy wafers](results/figures/robustness.png)

---

## 📦 Dataset

[WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map): 811,457 real wafer maps from 46,293 production batches. Of these, 172,950 are labelled by experts and 25,519 show one of the 8 patterns. The data is not included in this repository.

---

## ⚠️ Limitations

- Faint defects are often missed when "no pattern" is a possible answer: 62% of scratches and 70% of Loc wafers are found
- Rare patterns have few test wafers (24 Near-full, 83 Donut), so their scores are rough
- The nine-class result comes from one run. A first, shorter version (`results/earlier/`) was retrained for longer, so that test set was opened twice
- Some labels are unclear: three separately trained models gave the same "wrong" answer on 4.2% of test wafers

---

## 🔮 Future Improvements

- Train with 224 × 224 inputs on a GPU
- Tune how long the autoencoder is trained
- Repeat the nine-class run with more seeds
- Recheck the unclear labels
- Recognise several patterns on one wafer

---

## 📚 References

- M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets", *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 1–12, 2015.
- Shin and Yoo, 2023, [CNN results on WM-811K](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/).

---

## 👨‍💻 Author

[@jatinshiba](https://github.com/jatinshiba)

**Acknowledgements.** The idea follows an earlier wafer-map project by another person. None of its code, data or results were used. The code was written and the experiments were run with the help of Claude, an AI assistant by Anthropic.
