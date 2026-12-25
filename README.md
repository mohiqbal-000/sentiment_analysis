# Review Signal

A Flask sentiment-analysis project comparing Logistic Regression, linear SVM, and RBF SVM classifiers on movie reviews. It trains TF-IDF text pipelines, tunes model parameters with stratified cross-validation, evaluates on held-out reviews, and serves real-time predictions in a web interface.

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python app.py
```

Open http://127.0.0.1:5000. The first training run downloads the 84 MB IMDb Large Movie Review Dataset from Stanford. The default stratified 8,000-review training subset keeps cross-validation practical, while evaluation uses IMDb's official test partition; use `python train.py --sample-size 0` to train on all available training reviews. Set `--jobs 1` if the machine is memory-constrained.

Training writes `sentiment_model.joblib`, `metrics.json`, `model_comparison.csv`, `confusion_matrix.png`, and `roc_curve.png` to `artifacts/`. The app loads the model and metrics from that folder at startup. The generated artifacts and downloaded dataset are excluded from Git.

## Use another labeled CSV

The CSV needs a text column named `review` or `text`, and a label column named `sentiment` or `label`. Labels may be `positive` / `negative`, or numeric `1` / `0` (IMDb-style `4` / `0` is also accepted).

```powershell
python train.py --csv .\reviews.csv --sample-size 8000 --cv 3
```

For an offline UI/demo run, use the small illustrative sample included with the project:

```powershell
python train.py --csv .\examples\offline_demo_reviews.csv --sample-size 0 --cv 2 --jobs 1
```

This tiny sample only verifies the workflow and UI; its metrics are not representative. Use the IMDb dataset for project results.

## Method and results

Reviews are HTML-decoded and stripped of markup. `TfidfVectorizer` lowercases and tokenizes text, removes English stop words, and represents unigram/bigram features with sublinear term frequency. The classifier is selected by the highest cross-validated F1 score on the training partition. A stratified 80/20 split holds out test reviews for accuracy, precision, recall, F1, ROC AUC, the confusion matrix, and the ROC curve. Training also saves a model-comparison CSV. Confidence scores are model probabilities when available, or decision strength for a linear SVM; they are not necessarily calibrated.

| Model | Tuned parameters |
| --- | --- |
| Logistic Regression | `C`: 0.5, 1.0, 2.0 |
| Linear SVM | `C`: 0.5, 1.0, 2.0 |
| RBF SVM | `C`: 1.0, 2.0; `gamma`: scale |

The prediction API accepts `POST /api/predict` with `{"text": "..."}`. Reviews are limited to 10,000 characters.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Deploy on Render

1. Push the project to a GitHub, GitLab, or Bitbucket repository.
2. In Render, select **New + > Blueprint** and connect that repository. Render reads [render.yaml](render.yaml) to configure the web service.
3. The build installs `requirements.txt` and trains the model on a stratified 5,000-review subset (`--cv 2 --jobs 1`). The generated model and metrics are included with that deploy even though `artifacts/` is ignored by Git.
4. Wait for the build and deploy to finish, then open the Render service URL. The free instance may spin down while idle and take longer to respond to its first request.

The initial build downloads and extracts the IMDb dataset, so it needs enough build time and disk space. If the build exceeds the free instance's available resources or time, use a paid plan or pre-train the model and provide the generated artifacts during the build.

For Heroku, use the included `Procfile`; configure the Python buildpack, install `requirements.txt`, and generate or supply the model artifacts during the release build. Model and dataset files are intentionally not committed by default.

## Project files

- `app.py`: Flask page and prediction API.
- `train.py`: IMDb download, preprocessing, cross-validation, metrics, plots, and model export.
- `templates/index.html` and `static/`: Responsive review-analysis interface.
- `tests/test_app.py`: API and page tests.
- `artifacts/`: Generated model, metrics, plots, and comparison table.