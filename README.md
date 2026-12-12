# Symptom-Based Disease Prediction: Attention Embeddings + Co-occurrence Features (v1 Baseline)

Predicts diseases from patient-reported symptoms by combining **severity-weighted attention embeddings**, **symptom co-occurrence (SVD) features** and **structured symptom vectors** in a multi-branch neural network, with explainability plots (attention heatmaps, SHAP, t-SNE).

> 🔄 **An improved version of this project is available:** [Enhanced-Disease-Prediction-System-](https://github.com/Chaitali2004/Enhanced-Disease-Prediction-System-) adds contrastive pre-training, a graph attention network, hierarchical attention and an ablation study, and fixes the data-leakage issue listed under [Limitations](#limitations) below. This repository is kept as the **v1 baseline**.

> ⚠️ **Disclaimer:** Academic project. Not a medical device. Do not use for real diagnosis.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Dataset](#dataset)
3. [Pipeline](#pipeline)
4. [Model](#model)
5. [Results](#results)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Limitations](#limitations)
9. [Future Work](#future-work)
10. [Author](#author)

---

## Motivation

Early, accurate disease prediction supports faster care. This project explores:

- How symptoms relate to diseases
- Whether weighting symptoms by importance (severity) helps
- How to make predictions interpretable for clinical insight

---

## Dataset

| Property | Value |
|---|---|
| File | `DiseaseAndSymptoms.csv` (not included in this repo) |
| Columns | `Disease`, `Symptom_1` … `Symptom_17` |
| Split | 80% train / 20% test, stratified, `random_state=42` |

Download the public Kaggle *Disease Symptom Prediction* dataset and set `DATA_PATH` in `code.py`.

**Preprocessing:** missing symptoms are filled with `none`, then each patient becomes a list of symptoms. Per-symptom severity (1–5) is estimated from **symptom frequency** across the dataset. It is not a clinical severity score.

---

## Pipeline

1. **Symptom embedding:** each symptom is converted to a 50-d vector using pre-trained **GloVe** (`glove-wiki-gigaword-50`); multi-word symptoms are averaged.
2. **Attention × severity (50-d):** for each patient, a dot-product attention score of every symptom against the patient's mean symptom vector is computed, multiplied by the normalised severity, and used to take a weighted sum of the symptom vectors.
3. **Co-occurrence features (16-d):** a symptom–symptom co-occurrence matrix is reduced with **TruncatedSVD**; a patient's vector is the sum of their symptoms' SVD vectors.
4. **Structured features:** multi-hot encoding of the symptoms present (`MultiLabelBinarizer`).
5. **Scaling:** `StandardScaler` on the attention and co-occurrence features.
6. **Classification:** the three feature blocks go into a multi-branch neural network (below).
7. **Explainability:** confusion matrix, attention heatmaps, top predictive symptoms per disease, SHAP, t-SNE.

> The attention here is a fixed dot-product weighting, not a learned attention layer, and the co-occurrence features come from matrix factorisation, not a graph neural network. The graph-neural-network version is in the [v2 repository](https://github.com/Chaitali2004/Enhanced-Disease-Prediction-System-).

---

## Model

Three input branches, each `Dense → Dropout → BatchNorm`, are concatenated and passed through a shared layer:

```
Attention (50-d)    → Dense 128 ─┐
Co-occurrence (16-d)→ Dense 64  ─┼─ concat → Dense 256 → Dropout → BatchNorm → Softmax
Structured (multi-hot) → Dense 128 ─┘
```

- Optimizer: Adam (lr = 1e-3), loss: categorical cross-entropy
- Up to 50 epochs, batch size 32, 20% of the training data used for validation
- Early stopping on validation loss (patience 10, best weights restored)

---

## Results

Reported on the held-out 20% test set:

```
Accuracy: ~0.95
Precision / recall / F1 per disease: see the classification report printed by code.py
```

<img width="600" alt="Training metrics and classification report" src="https://github.com/user-attachments/assets/1be9641d-5b22-4bdf-8a35-9a24d583cd30" />

> This accuracy is optimistic; see [Limitations](#limitations).

### Visualizations

**Confusion matrix**: true vs. predicted diseases

<img width="600" alt="Confusion matrix" src="https://github.com/user-attachments/assets/e0aa901c-7019-4dd0-80ae-a52b6489d5ed" />

**Attention × severity heatmap**: which symptoms matter most for individual patients

<img width="700" alt="Attention heatmap" src="https://github.com/user-attachments/assets/e8468965-c2b0-42ea-b73d-fdc50f268a68" />

**Top predictive symptoms per disease**

<img width="450" alt="Top symptoms 1" src="https://github.com/user-attachments/assets/b26f4526-6bab-4bef-9997-10f7d001f4f6" />
<img width="450" alt="Top symptoms 2" src="https://github.com/user-attachments/assets/ea939dd5-4fdf-4fc5-a84f-614211ef0e52" />
<img width="450" alt="Top symptoms 3" src="https://github.com/user-attachments/assets/11ef672c-6ac4-418b-89b8-b9321549a627" />

**SHAP**: global and local feature contributions

<img width="700" alt="SHAP plot" src="https://github.com/user-attachments/assets/6129747f-3525-482f-b9ab-0b4b138e858b" />

**t-SNE of patient embeddings**: patients coloured by disease

<img width="700" alt="t-SNE" src="https://github.com/user-attachments/assets/18bb2fdd-d6ac-4061-bd73-b4d986d50e08" />

**Example prediction**

<img width="600" alt="Example usage" src="https://github.com/user-attachments/assets/5dcda35a-2334-49cc-8133-0a7fc39c4cca" />

---

## Installation

Requires **Python 3.9+**.

```bash
git clone https://github.com/Chaitali2004/Predicting-Human-Diseases-from-Symptoms-Attention-Graph-Embeddings-and-Deep-Learning.git
cd Predicting-Human-Diseases-from-Symptoms-Attention-Graph-Embeddings-and-Deep-Learning

python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

pip install pandas numpy matplotlib seaborn networkx scikit-learn gensim tensorflow shap umap-learn
```

GloVe embeddings (about 66 MB) are downloaded automatically by `gensim` on the first run.

---

## Usage

1. Open `code.py` and set the dataset path:

   ```python
   DATA_PATH = r"path/to/DiseaseAndSymptoms.csv"
   ```

2. Run it. The script is organised in `# %%` cells, so it works well in VS Code, Spyder or Jupyter, which is also needed for the SHAP force plot:

   ```bash
   python code.py
   ```

3. Predict for new symptoms (the script already includes examples):

   ```python
   predict_disease(["fever", "cough", "fatigue"])
   ```

   Symptom names must match the dataset's spelling (for example `high_fever`).

---

## Limitations

- **Data leakage:** the severity map, co-occurrence matrix, scalers and encoders are fitted on the **full dataset before the train/test split**, so test information leaks into training. Reported accuracy is therefore optimistic. The v2 repository fixes this by splitting first.
- The dataset has many repeated symptom combinations, which can inflate accuracy further.
- Severity is derived from symptom frequency, not clinical data.
- Attention is a fixed heuristic, not learned.
- No validation on real patient data.

---

## Future Work

- Move to the [v2 pipeline](https://github.com/Chaitali2004/Enhanced-Disease-Prediction-System-) (already implemented)
- Temporal symptom progression for longitudinal prediction
- Validation on larger, real-world datasets

---

## Author

**Chaitali Jain**, B.Tech student, AI & Data Science

## License

MIT License © 2025 Chaitali Jain. See `LICENSE`.
