from pathlib import Path
import warnings

import joblib
import numpy as np
from keybert import KeyBERT
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, pairwise_distances

KEYBERT_MODEL = KeyBERT()
CROSS_ENCODER = CrossEncoder("cross-encoder/nli-deberta-v3-base")


def sentence(s1, s2):
    scores = CROSS_ENCODER.predict([(s1, s2)])
    return np.asarray(scores[0]).ravel()


def _extract_keyword_strings(text):
    return [keyword for keyword, _ in KEYBERT_MODEL.extract_keywords(text)]


def keywords(s1, s2):
    keywords1_str = _extract_keyword_strings(s1)
    keywords2_str = _extract_keyword_strings(s2)

    if not keywords1_str and not keywords2_str:
        return [0.0, 0.0, 1.0, 0.0]

    all_keywords = [" ".join(keywords1_str), " ".join(keywords2_str)]

    try:
        tfidf_matrix = TfidfVectorizer().fit_transform(all_keywords).toarray()
    except ValueError:
        # Handles cases like empty vocabulary after preprocessing.
        return [0.0, 0.0, 1.0, 0.0]

    tfidf_binary = (tfidf_matrix > 0).astype(int)

    cosine_sim = cosine_similarity([tfidf_matrix[0]], [tfidf_matrix[1]])[0][0]
    euclidean_dist = euclidean_distances([tfidf_matrix[0]], [tfidf_matrix[1]])[0][0]
    manhattan_distance = pairwise_distances(
        [tfidf_matrix[0]], [tfidf_matrix[1]], metric="manhattan"
    )[0][0]

    if not tfidf_binary[0].any() and not tfidf_binary[1].any():
        jaccard_similarity = 1.0
    else:
        jaccard_similarity = jaccard_score(
            tfidf_binary[0], tfidf_binary[1], average="binary", zero_division=0
        )

    return [
        float(cosine_sim),
        float(euclidean_dist),
        float(jaccard_similarity),
        float(manhattan_distance),
    ]


def build_feature_matrix(sentence1, sentence2):
    k_sim = keywords(sentence1, sentence2)
    s_val = np.asarray(sentence(sentence1, sentence2)).ravel()
    return [float(x) for x in (k_sim + s_val.tolist())]


def predict_score(feature_matrix, model_path="regression_model_RandomForest.pkl"):
    model_file = Path(__file__).with_name(model_path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_file}. "
            "Place the trained model in the project root before running predictions."
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message=r"X does not have valid feature names, but .* was fitted with feature names",
        )
        model = joblib.load(model_file)
        prediction = model.predict([feature_matrix])
    return float(prediction[0])


def main():
    d2 = "Abstraction and reusability."
    s21 = (
        "Modular, reusable code, allowing faster deployment of solutions, "
        "and a more general view of a solution."
    )

    feature_matrix = build_feature_matrix(d2, s21)
    score = predict_score(feature_matrix)
    print(d2)
    print(s21)
    print(f"score: {score:.4f}")


if __name__ == "__main__":
    main()
