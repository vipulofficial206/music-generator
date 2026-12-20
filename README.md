# 🎵 SonicSense AI: Music Genre Classification

SonicSense AI is a deep learning music genre classification system and interactive Streamlit web application. It classifies audio tracks across **10 genres** (`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`) by segmenting 30-second tracks into 3-second clips, extracting 26 acoustic features per segment, and applying mean-probability consensus inference.

The repository also includes a comparative study (with notebooks and an IEEE-format paper) evaluating a **Standard Segmented ANN**, a **Mel-Spectrogram CNN**, an **ANN–Fuzzy Hybrid** model, and a **Fuzzy-Only** baseline.

---

## ✨ Key Features

- **Segmented Inference (`main.py`)**: Splits uploaded `.wav` or `.mp3` tracks (first 30s at 22,050 Hz, mono) into up to 10 contiguous 3-second segments and averages predicted class probabilities across all segments to reduce sensitivity to intros, solos, and local noise.
- **26-Dimensional Acoustic Feature Vector**: Combines timbral, spectral, and rhythmic descriptors extracted via `librosa`.
- **Interactive Streamlit UI**:
  - **🔍 Neural Scanner**: Upload `.wav`/`.mp3` audio, listen in-browser, run inference, and inspect the predicted genre, confidence score, and per-genre probability distribution (Plotly).
  - **📈 Analytics Dashboard**: Feature correlation heatmap (Seaborn) and class distribution chart (Plotly) from `features_segmented.csv`.
  - **📘 Technical Paper**: In-app summary of the segmented ANN methodology.
- **Comparative Research Suite**: Jupyter notebooks (`ann.ipynb`, `ann_fuzzy.ipynb`, `ann_fuzzy_only.ipynb`, `train.ipynb`).

---

## 🛠️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Frontend & Dashboard** | [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/) |
| **Deep Learning** | [TensorFlow / Keras](https://www.tensorflow.org/) |
| **Audio Processing** | [Librosa](https://librosa.org/) |
| **Preprocessing & Metrics** | [Scikit-learn](https://scikit-learn.org/), [Joblib](https://joblib.readthedocs.io/) |
| **Data & Visualization** | [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Seaborn](https://seaborn.pydata.org/), [Matplotlib](https://matplotlib.org/) |

---

## 📊 Dataset & Feature Engineering

- **Source Collection**: 1,000 audio tracks (100 tracks × 10 genres, 30s each, mono, 22,050 Hz).
- **Temporal Segmentation**: Each 30s track is sliced into 10 non-overlapping 3s segments (incomplete trailing segments discarded), yielding **`features_segmented.csv` with 9,981 samples × 27 columns** (26 features + `label`):
  - `blues` (1,000), `pop` (1,000), `metal` (1,000), `reggae` (1,000), `rock` (999), `disco` (999), `classical` (998), `hiphop` (998), `country` (997), `jazz` (990).
- **Extracted Features (26 per segment)**:
  - **Spectral & Rhythmic (6)**: `chroma_stft`, `rms`, `spectral_centroid`, `spectral_bandwidth`, `rolloff`, `zero_crossing_rate`
  - **Timbral (20)**: `mfcc1` – `mfcc20` (mean across frames)
- **Preprocessing**: `StandardScaler` Z-score normalization and `LabelEncoder`, with a stratified **85% train / 15% test** split (`1,498` test segments for the segmented tabular models).

---

## 🧠 Model Architectures

1. **Standard Segmented ANN (`ann.ipynb` → `music_gen_ann.keras`)** — *Production model used in `main.py`*
   - `Input(26)` → `Dense(512, ReLU, L2=1e-4)` → `BatchNorm` → `Dropout(0.3)` → `Dense(256, ReLU, L2=1e-4)` → `BatchNorm` → `Dropout(0.3)` → `Dense(64, ReLU)` → `Dense(10, Softmax)`
   - Trained with Adam, `sparse_categorical_crossentropy`, batch size `64`, `EarlyStopping(patience=12)`, and `ReduceLROnPlateau(factor=0.5, patience=5)`.
2. **Mel-Spectrogram CNN (`train.ipynb` → `training_hist.json`)**
   - 2D CNN (`Conv2D` 32/64 blocks + `MaxPooling2D`) trained on 150×150 spectrogram images for 30 epochs.
3. **ANN–Fuzzy Hybrid (`ann_fuzzy.ipynb` → `music_gen_ann_with_fuzzy.keras`)**
   - Custom trainable `FuzzyLayer` using Gaussian membership functions ($\mu_{ij}(x_i) = \exp(-(x_i - c_{ij})^2 / (2\sigma_{ij}^2))$ with 3 memberships per feature) followed by the same `512 → 256 → 64 → 10` dense backbone.
4. **Fuzzy-Only Baseline (`ann_fuzzy_only.ipynb`)**
   - `FuzzyLayer(num_memberships=3)` → `Flatten` → `Dense(10, Softmax)` without hidden dense layers.

---

## 📈 Experimental Results

### Overall Model Comparison

| Model | Notebook | Input | Test Support | Test Accuracy | Macro F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Standard Segmented ANN** | `ann.ipynb` | 26 audio features | 1,498 | **90%** | **0.90** |
| **Mel-Spectrogram CNN** | `train.ipynb` | 150×150 spectrogram | 2,796 | **89%** | **0.89** |
| **ANN–Fuzzy Hybrid (3 memberships)** | `ann_fuzzy.ipynb` | 26 audio features | 1,498 | **88%** | **0.88** |
| **Fuzzy-Only Baseline** | `ann_fuzzy_only.ipynb` | 26 audio features | 1,498 | **66%** | **0.66** |

> **CNN Training Progression (`training_hist.json`, 30 epochs)**: Training accuracy reached **96.14%** (loss `0.1102`), with validation accuracy peaking at **90.13%** (epoch 28) and finishing at **88.73%** (epoch 30).

### Per-Genre Classification Reports (Test Set)

| Genre | Standard ANN (P / R / F1) | ANN–Fuzzy Hybrid (P / R / F1) | Mel-Spectrogram CNN (P / R / F1) | Fuzzy-Only (P / R / F1) |
| :--- | :---: | :---: | :---: | :---: |
| **Blues** | 0.92 / 0.93 / 0.92 | 0.87 / 0.85 / 0.86 | 0.81 / 0.96 / 0.88 | 0.66 / 0.65 / 0.65 |
| **Classical** | 0.93 / 0.94 / 0.93 | 0.91 / 0.96 / 0.94 | 0.93 / 0.99 / 0.96 | 0.87 / 0.93 / 0.90 |
| **Country** | 0.90 / 0.86 / 0.88 | 0.81 / 0.78 / 0.79 | 0.84 / 0.86 / 0.85 | 0.54 / 0.50 / 0.52 |
| **Disco** | 0.86 / 0.88 / 0.87 | 0.84 / 0.82 / 0.83 | 0.84 / 0.92 / 0.87 | 0.51 / 0.57 / 0.53 |
| **Hip Hop** | 0.93 / 0.91 / 0.92 | 0.94 / 0.91 / 0.92 | 0.95 / 0.88 / 0.91 | 0.67 / 0.59 / 0.63 |
| **Jazz** | 0.84 / 0.93 / 0.88 | 0.88 / 0.90 / 0.89 | 0.94 / 0.93 / 0.93 | 0.67 / 0.69 / 0.68 |
| **Metal** | 0.95 / 0.95 / 0.95 | 0.91 / 0.95 / 0.93 | 0.93 / 0.96 / 0.95 | 0.78 / 0.85 / 0.81 |
| **Pop** | 0.95 / 0.93 / 0.94 | 0.94 / 0.90 / 0.92 | 0.90 / 0.89 / 0.89 | 0.77 / 0.79 / 0.78 |
| **Reggae** | 0.89 / 0.87 / 0.88 | 0.85 / 0.91 / 0.88 | 0.94 / 0.74 / 0.83 | 0.59 / 0.61 / 0.60 |
| **Rock** | 0.87 / 0.83 / 0.85 | 0.81 / 0.78 / 0.80 | 0.83 / 0.74 / 0.78 | 0.54 / 0.45 / 0.49 |
| **Macro / Weighted Avg** | **0.90 / 0.90 / 0.90** | **0.88 / 0.88 / 0.88** | **0.89 / 0.89 / 0.89** | **0.66 / 0.66 / 0.66** |

### Key Takeaways
- **Standard Segmented ANN outperformed both CNN and ANN–Fuzzy** on the 10-genre task (**90%** accuracy), while being much lighter and faster to train than the spectrogram CNN.
- **Distinct acoustic signatures** (`metal`, `classical`, `pop`, `hiphop`) achieved **0.92–0.95 F1** with the Standard ANN, whereas overlapping genres (`rock`, `disco`, `country`) showed the most cross-genre confusion.
- **Randomly initialized trainable Gaussian fuzzy layers** added parameter and optimization overhead without improving accuracy over standard dense layers with BatchNorm and Dropout.

---

## 📂 Project Structure

```text
.
├── main.py                      # Streamlit production app (SonicSense AI)
├── requirements.txt             # Python dependencies
├── ann.ipynb                    # Standard Segmented ANN training & evaluation
├── ann_fuzzy.ipynb              # ANN-Fuzzy Hybrid (3 Gaussian memberships)
├── ann_fuzzy_only.ipynb         # Fuzzy-only baseline (no hidden dense layers)
├── train.ipynb                  # Mel-Spectrogram 2D CNN training & evaluation
├── training_hist.json           # CNN 30-epoch training/validation history
├── .gitignore                   # Excludes datasets, audio, checkpoints, caches
└── (generated locally by notebooks, gitignored)
    ├── dataset/                 # 10-genre audio dataset (1,000 .wav tracks)
    ├── features_segmented.csv   # 9,981 segmented feature vectors
    ├── music_gen_ann.keras      # Trained Standard ANN weights
    ├── scaler.joblib            # Fitted StandardScaler
    └── encoder.joblib           # Fitted LabelEncoder
```

---

## 📦 Installation & Usage

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/vipulofficial206/music-generator.git
   cd music-generator
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train / Generate Artifacts** *(if `music_gen_ann.keras`, `scaler.joblib`, `encoder.joblib`, and `features_segmented.csv` are not already present)*:
   - Place the 10-genre `.wav` dataset under `dataset/<genre>/`.
   - Run `ann.ipynb` to extract `features_segmented.csv` and train/save the model, scaler, and encoder.

4. **Launch the Streamlit App**:
   ```bash
   streamlit run main.py
   ```
