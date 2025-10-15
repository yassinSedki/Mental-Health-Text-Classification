# GODS Hackaton: Mental Health Text Classification

## Overview

This project builds a multi‑class text classifier to categorize forum posts from a mental health support community. Given a post `title` and `content`, the model predicts one of several categories, such as `anxiety`, `depression`, `suicidal-thoughts-and-self-harm`, `relationship-and-family-issues`, and `ptsd-and-trauma`.

## Repository Structure

- `Hackaton.ipynb` — end‑to‑end notebook with preprocessing, modeling, evaluation, and test inference.
- `data/train.csv` — labeled training data (`id,title,content,target`).
- `data/test.csv` — unlabeled test data (`id,title,content`).
- `data/output*.csv` — prediction submissions generated from the notebook (latest is `output5.csv`).

## Setup

1. Use Python 3.11 (as the notebook metadata indicates). Other versions may work but are not guaranteed.
2. Install dependencies:
   - `pandas`
   - `scikit-learn`
   - `nltk`

Example (Windows PowerShell):

```
pip install pandas scikit-learn nltk
```

The notebook downloads NLTK resources (`stopwords`, `wordnet`) at runtime. If you run offline, pre‑download these packages:

```
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

## Data

- Train: `data/train.csv` with columns
  - `id` (int), `title` (str), `content` (str), `target` (str category)
- Test: `data/test.csv` with columns
  - `id` (int), `title` (str), `content` (str)

Posts are long and conversational; preprocessing consolidates `title` and `content` into a single `text` feature.

## Workflow (Notebook)

1. Load and inspect data; drop rows with missing `target` in train.
2. Encode labels (`LabelEncoder`) and combine `title + content` into `text`.
3. Clean text (lowercase, remove numbers/punctuation/extra spaces), remove stopwords, lemmatize tokens (NLTK).
4. Vectorize with `TfidfVectorizer` to get sparse features.
5. Split into train/validation; train classical ML models:
   - `SVC` (linear/RBF)
   - `RandomForestClassifier`
6. Evaluate using accuracy and per‑class precision/recall/f1.
7. Apply the pipeline to `data/test.csv`, produce predictions, and save to `data/output5.csv`.

## Running the Notebook

1. Open `Hackaton.ipynb` in Jupyter or your IDE.
2. Run cells top‑to‑bottom. Ensure `data/` folder is present alongside the notebook.
3. After training, the final cells write predictions to `data/output5.csv`.

## Tips & Potential Improvements

- Use `StratifiedKFold` cross‑validation to stabilize metrics across classes.
- Tune `TfidfVectorizer` (`ngram_range=(1,2)`, `min_df`, `max_df`) and model hyperparameters.
- Try `LogisticRegression` or `LinearSVC` as strong baselines for TF‑IDF features.
- Address class imbalance via `class_weight='balanced'` (SVC/LogReg) or sampling.
- Consider simple text normalization (keep apostrophes), or domain‑specific stopwords.

## Outputs

- Submission file: `data/output5.csv` with columns `id,predicted_target`.
- Earlier runs (`output.csv` .. `output4.csv`) are previous iterations; the latest is typically the one to submit.

## Hackathon Context

This work was developed during the GODS Hackaton by IEEE ENSI SB.

