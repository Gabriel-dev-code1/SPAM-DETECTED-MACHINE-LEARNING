from __future__ import annotations

from flask import Blueprint, render_template, request, jsonify
from pathlib import Path
import joblib
import math

bp = Blueprint("main", __name__)


def _load_model(artifacts_dir: str):
    vectorizer_path = Path(artifacts_dir) / "tfidf_vectorizer.joblib"
    model_path = Path(artifacts_dir) / "model_logreg.joblib"

    if not vectorizer_path.exists() or not model_path.exists():
        return None, None

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)
    return vectorizer, model


def _extract_text_from_request() -> str:
    text = request.form.get("email_text", "").strip()
    file = request.files.get("email_file")
    if file and file.filename:
        try:
            content = file.read().decode("utf-8", errors="ignore")
            if content:
                text = content
        except Exception:
            pass
    return text


def _top_contributing_tokens(model, vectorizer, text: str, top_k: int = 8):
    analyzer = vectorizer.build_analyzer()
    tokens = analyzer(text)
    if not tokens:
        return {"spam": [], "ham": []}

    vocab = vectorizer.vocabulary_
    counts = {}
    for tok in tokens:
        if tok in vocab:
            counts[tok] = counts.get(tok, 0) + 1

    if getattr(model, "coef_", None) is None:
        return {"spam": [], "ham": []}

    coef = model.coef_[0]
    items = []
    for tok, freq in counts.items():
        idx = vocab.get(tok)
        if idx is None:
            continue
        items.append((tok, freq * float(coef[idx])))

    items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
    spam_tokens = [t for t, s in items_sorted if s > 0][:top_k]
    ham_tokens = [t for t, s in sorted(items, key=lambda x: x[1]) if s < 0][:top_k]
    return {"spam": spam_tokens, "ham": ham_tokens}


@bp.route("/", methods=["GET"]) 
def index():
    return render_template("index.html")


@bp.route("/predict", methods=["POST"]) 
def predict():
    base_dir = Path(__file__).resolve().parent.parent
    artifacts_dir = str(base_dir / "artifacts")

    vectorizer, model = _load_model(artifacts_dir)
    if model is None:
        return jsonify({
            "ok": False,
            "error": "Modelo não encontrado. Treine o modelo primeiro no notebook e tente novamente."
        }), 400

    text = _extract_text_from_request()
    if not text:
        return jsonify({"ok": False, "error": "Forneça um texto ou anexe um arquivo."}), 400

    X = vectorizer.transform([text])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        spam_idx = list(model.classes_).index(1) if 1 in model.classes_ else 1
        spam_prob = float(probs[spam_idx])
    else:
        decision = float(model.decision_function(X)[0])
        spam_prob = 1 / (1 + math.exp(-decision))

    pred = int(model.predict(X)[0])
    contrib = _top_contributing_tokens(model, vectorizer, text, top_k=8)

    if pred == 1:
        explanation = "Este email é provavelmente SPAM pelas seguintes palavras/termos: " + ", ".join(contrib["spam"]) 
    else:
        explanation = "Este email parece NÃO ser spam. Indicadores de legitimidade: " + ", ".join(contrib["ham"]) 

    return jsonify({
        "ok": True,
        "prediction": "spam" if pred == 1 else "nao_spam",
        "spam_probability": round(spam_prob, 4),
        "explanation": explanation,
        "top_tokens": contrib,
    })
