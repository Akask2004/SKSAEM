# ASAG Demo Web App

This project is a small Automatic Short Answer Grading (ASAG) demo:
- 5 demo questions
- Individual score per answer
- Final average score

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
