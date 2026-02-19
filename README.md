# ASAG Demo Web App

This project is a small Automatic Short Answer Grading (ASAG) demo:
- 5 demo questions
- Individual score per answer
- Final average score
## ASAG Feature Extraction & Scoring Logic

The `asag.py` module implements the core grading pipeline by combining keyword-based and semantic similarity features with a trained regression model.

### 1. Semantic Sentence Similarity
A transformer-based **CrossEncoder (nli-deberta-v3-base)** computes deep semantic similarity between the reference answer and student response, capturing contextual meaning beyond surface words.

### 2. Keyword Extraction
**KeyBERT** extracts important keywords from both answers. These keywords represent the main concepts used for comparison.

### 3. Keyword Similarity Metrics
Extracted keywords are converted into TF-IDF vectors and multiple similarity measures are computed:
- **Cosine similarity** — semantic closeness
- **Euclidean distance** — vector distance
- **Manhattan distance** — absolute feature difference
- **Jaccard similarity** — keyword overlap

### 4. Feature Matrix Construction
All keyword similarity scores are combined with the transformer semantic score to form a unified feature vector representing answer similarity.

### 5. Score Prediction
A pre-trained **Random Forest regression model** (`regression_model_RandomForest.pkl`) is loaded using Joblib and used to predict the final grading score.

### 6. Robustness Handling
The module includes safeguards for:
- Empty keyword cases
- TF-IDF vocabulary errors
- Model version warnings during loading

Overall, this pipeline enables accurate and automated grading by integrating statistical, lexical, and deep semantic similarity signals.

## Project structure
- `app.py`: Flask web app
- `asag.py`: feature extraction and score prediction logic
- `templates/`: UI templates

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Model file
`asag.py` expects a trained model file named `regression_model_RandomForest.pkl` in the project root.

This file is intentionally ignored in `.gitignore` because large model files are usually not committed to standard GitHub repos.

## Run
```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## Optional debug mode
```bash
set FLASK_DEBUG=1
python app.py
```
