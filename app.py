import os

from flask import Flask, render_template, request

from asag import build_feature_matrix, predict_score

app = Flask(__name__)

DEMO_QUESTIONS = [
    {
        "question": "What are the main advantages of object-oriented programming?",
        "reference_answer": "Abstraction and reusability.",
    },
    {
        "question": "Why is modular code useful in software projects?",
        "reference_answer": "Modular code improves maintainability, testing, and reuse.",
    },
    {
        "question": "What is encapsulation in OOP?",
        "reference_answer": "Encapsulation binds data and methods and restricts direct access to some details.",
    },
    {
        "question": "What is inheritance in OOP?",
        "reference_answer": "Inheritance lets a class reuse and extend behavior from another class.",
    },
    {
        "question": "What is polymorphism in OOP?",
        "reference_answer": "Polymorphism allows one interface to represent different underlying forms.",
    },
]


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", questions=DEMO_QUESTIONS)


@app.route("/submit", methods=["POST"])
def submit():
    results = []
    total_score = 0.0

    for idx, item in enumerate(DEMO_QUESTIONS):
        user_answer = request.form.get(f"answer_{idx}", "").strip()
        reference = item["reference_answer"]

        if user_answer:
            features = build_feature_matrix(reference, user_answer)
            score = predict_score(features)
        else:
            score = 0.0

        total_score += score
        results.append(
            {
                "question": item["question"],
                "reference_answer": reference,
                "user_answer": user_answer,
                "score": round(score, 4),
            }
        )

    final_score = round(total_score / len(DEMO_QUESTIONS), 4)
    return render_template("result.html", results=results, final_score=final_score)


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1")
