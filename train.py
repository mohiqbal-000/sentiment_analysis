import argparse
import html
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def clean_review(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def download_imdb(data_dir=DATA_DIR):
    dataset_dir = Path(data_dir) / "aclImdb"
    if dataset_dir.is_dir():
        return dataset_dir

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    archive = Path(data_dir) / "aclImdb_v1.tar.gz"
    if not archive.is_file():
        print("Downloading the IMDb Large Movie Review Dataset (84 MB)...")
        urllib.request.urlretrieve(IMDB_URL, archive)
    print("Extracting IMDb reviews...")
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(Path(data_dir), filter="data")
    return dataset_dir


def load_imdb(data_dir=DATA_DIR):
    dataset_dir = download_imdb(data_dir)
    records = []
    for split in ("train", "test"):
        for label in ("neg", "pos"):
            folder = dataset_dir / split / label
            for review_path in folder.glob("*.txt"):
                records.append(
                    {
                        "review": clean_review(review_path.read_text(encoding="utf-8", errors="replace")),
                        "sentiment": "positive" if label == "pos" else "negative",
                        "split": split,
                    }
                )
    return pd.DataFrame.from_records(records)


def load_csv(csv_path):
    data = pd.read_csv(csv_path)
    normalized_columns = {str(column).strip().lower(): column for column in data.columns}
    text_column = next((normalized_columns[name] for name in ("review", "text", "sentence") if name in normalized_columns), None)
    label_column = next((normalized_columns[name] for name in ("sentiment", "label", "polarity") if name in normalized_columns), None)
    if text_column is None or label_column is None:
        raise ValueError("CSV must have review/text and sentiment/label columns.")

    data = data[[text_column, label_column]].copy()
    data.columns = ["review", "sentiment"]
    data = data.dropna()
    data["review"] = data["review"].map(clean_review)
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()
    data["sentiment"] = data["sentiment"].replace({"1": "positive", "0": "negative", "4": "positive"})
    if set(data["sentiment"].unique()) - {"positive", "negative"}:
        raise ValueError("Labels must be positive/negative or numeric 1/0 (or 4/0).")
    return data[data["review"].str.len() > 0]


def build_searches():
    stop_words = sorted(ENGLISH_STOP_WORDS.difference({"no", "nor", "not"}))
    vectorizer = TfidfVectorizer(stop_words=stop_words, ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
    return [
        (
            "Logistic Regression",
            Pipeline([("tfidf", vectorizer), ("classifier", LogisticRegression(max_iter=1_000, solver="liblinear"))]),
            {"classifier__C": [0.5, 1.0, 2.0]},
        ),
        (
            "Linear SVM",
            Pipeline([("tfidf", vectorizer), ("classifier", LinearSVC())]),
            {"classifier__C": [0.5, 1.0, 2.0]},
        ),
        (
            "RBF SVM",
            Pipeline([("tfidf", vectorizer), ("classifier", SVC(kernel="rbf", cache_size=512))]),
            {"classifier__C": [1.0, 2.0], "classifier__gamma": ["scale"]},
        ),
    ]


def plot_evaluation(model, texts, labels, output_dir):
    predicted = model.predict(texts)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predicted,
        labels=["negative", "positive"],
        display_labels=["Negative", "Positive"],
        cmap="YlGn",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("Held-out set - confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    classifier = model.named_steps["classifier"]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(texts)[:, list(classifier.classes_).index("positive")]
    else:
        raw_scores = model.decision_function(texts)
        scores = raw_scores if classifier.classes_[1] == "positive" else -raw_scores
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    roc_display = RocCurveDisplay.from_predictions(
        labels, scores, pos_label="positive", name="Selected model", ax=axis
    )
    roc_display.line_.set_color("#177b61")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#a2aaa5", linewidth=1)
    axis.set_title("Held-out set - ROC curve")
    figure.tight_layout()
    figure.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(figure)


def train(args):
    data = load_csv(args.csv) if args.csv else load_imdb()
    data = data.drop_duplicates(subset="review").reset_index(drop=True)
    if "split" in data.columns:
        training_data = data[data["split"] == "train"]
        test_data = data[data["split"] == "test"]
        if args.sample_size and len(training_data) > args.sample_size:
            per_class = max(1, args.sample_size // training_data["sentiment"].nunique())
            training_data = training_data.groupby("sentiment", group_keys=False).sample(
                n=per_class, random_state=args.seed
            )
        train_texts, train_labels = training_data["review"], training_data["sentiment"]
        test_texts, test_labels = test_data["review"], test_data["sentiment"]
    else:
        if args.sample_size and len(data) > args.sample_size:
            per_class = max(1, args.sample_size // data["sentiment"].nunique())
            data = data.groupby("sentiment", group_keys=False).sample(n=per_class, random_state=args.seed)
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            data["review"], data["sentiment"], test_size=0.2, random_state=args.seed, stratify=data["sentiment"]
        )
    selected_name = None
    selected_search = None
    leaderboard = []

    for name, pipeline, parameters in build_searches():
        print(f"Tuning {name} with {args.cv}-fold stratified cross-validation...")
        search = GridSearchCV(
            pipeline,
            parameters,
            scoring=make_scorer(f1_score, pos_label="positive"),
            cv=args.cv,
            n_jobs=args.jobs,
            refit=True,
            verbose=1,
        )
        search.fit(train_texts, train_labels)
        leaderboard.append(
            {
                "model_name": name,
                "cv_f1": round(float(search.best_score_), 4),
                "best_params": search.best_params_,
            }
        )
        if selected_search is None or search.best_score_ > selected_search.best_score_:
            selected_name = name
            selected_search = search

    best_model = selected_search.best_estimator_
    predictions = best_model.predict(test_texts)
    classifier = best_model.named_steps["classifier"]
    if hasattr(best_model, "predict_proba"):
        roc_scores = best_model.predict_proba(test_texts)[:, list(classifier.classes_).index("positive")]
    else:
        roc_scores = best_model.decision_function(test_texts)
        if classifier.classes_[1] != "positive":
            roc_scores = -roc_scores
    metrics = {
        "model_name": selected_name,
        "dataset_name": "Custom review CSV" if args.csv else "IMDb",
        "best_params": selected_search.best_params_,
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "precision": round(float(precision_score(test_labels, predictions, pos_label="positive", zero_division=0)), 4),
        "recall": round(float(recall_score(test_labels, predictions, pos_label="positive", zero_division=0)), 4),
        "f1": round(float(f1_score(test_labels, predictions, pos_label="positive", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test_labels, roc_scores)), 4),
        "training_rows": int(len(train_texts)),
        "test_rows": int(len(test_texts)),
        "cross_validation_folds": args.cv,
        "leaderboard": leaderboard,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, ARTIFACTS_DIR / "sentiment_model.joblib", compress=3)
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(leaderboard).to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    plot_evaluation(best_model, test_texts, test_labels, ARTIFACTS_DIR)
    print(f"\nSelected: {selected_name}")
    print(json.dumps(metrics, indent=2))
    print(f"\nModel and reports saved in {ARTIFACTS_DIR}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate IMDb sentiment classifiers.")
    parser.add_argument("--csv", help="Optional labeled CSV with review/text and sentiment/label columns.")
    parser.add_argument("--sample-size", type=int, default=8_000, help="Stratified training-row cap for faster CV; use 0 for all data (default: 8000).")
    parser.add_argument("--cv", type=int, default=3, help="Stratified cross-validation folds (default: 3).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel CV workers; set to 1 if memory is limited.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())