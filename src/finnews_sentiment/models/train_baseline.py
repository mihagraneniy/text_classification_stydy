"""Baseline: TF-IDF (1-2 граммы) + Logistic Regression.

Очистка текста (clean_text) встроена в TfidfVectorizer как preprocessor, поэтому
сохранённая модель принимает сырые тексты, и на inference preprocessing тот же самый.

Запуск из корня репо:
    python -m finnews_sentiment.models.train_baseline                 # параметры из configs/train_baseline.json
    python -m finnews_sentiment.models.train_baseline --config my.json
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from finnews_sentiment import config
from finnews_sentiment.features.preprocess import ID2LABEL, clean_text
from finnews_sentiment.models.evaluate import (
    compute_metrics,
    cross_val_macro_f1,
    load_processed,
    print_report,
    save_metrics,
    save_test_predictions,
    split_data,
)

DEFAULT_CONFIG = config.ROOT / "configs" / "train_baseline.json"


def build_baseline_pipeline(random_state: int = config.RANDOM_STATE) -> Pipeline:
    """TF-IDF по униграммам и биграммам + логистическая регрессия с параметрами по умолчанию."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def save_model(model, path, meta: Optional[Dict] = None) -> Path:
    """Сохраняет модель вместе с метаданными (метки, метрики) в один joblib-файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": {"id2label": ID2LABEL, **(meta or {})}}, path)
    print(f"Модель сохранена: {path}")
    return path


def load_model(path):
    """Загружает модель, сохранённую save_model. Возвращает (model, meta)."""
    bundle = joblib.load(Path(path))
    return bundle["model"], bundle.get("meta", {})


def train_baseline(
    df: pd.DataFrame,
    model_path=config.MODELS_DIR / "baseline.joblib",
    save: bool = True,
) -> Dict:
    """Обучает dummy (самый частый класс) и baseline, считает метрики на test и CV на train.

    Возвращает словарь с моделями, метриками и split, чтобы ноутбук мог работать дальше.
    """
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"train: {len(X_train)}, test: {len(X_test)}")

    # Нижняя граница: всегда предсказываем самый частый класс (neutral)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_metrics = compute_metrics(y_test, dummy.predict(X_test))

    baseline = build_baseline_pipeline()
    cv = cross_val_macro_f1(baseline, X_train, y_train)
    baseline.fit(X_train, y_train)
    y_pred = baseline.predict(X_test)
    baseline_metrics = compute_metrics(y_test, y_pred)

    print_report(y_test, y_pred, title="Baseline TF-IDF(1,2) + LogReg — test")
    print(f"Dummy macro F1:    {dummy_metrics['macro_f1']:.4f}")
    print(f"Baseline macro F1: {baseline_metrics['macro_f1']:.4f}  (CV на train: {cv['cv_macro_f1_mean']:.4f} ± {cv['cv_macro_f1_std']:.4f})")

    extra = {"n_train": len(X_train), "n_test": len(X_test)}
    if save:
        save_metrics("dummy_most_frequent", dummy_metrics, extra={**extra, "model": "DummyClassifier(most_frequent)"})
        save_metrics(
            "baseline",
            baseline_metrics,
            extra={**extra, **cv, "model": "TfidfVectorizer(ngram_range=(1, 2)) + LogisticRegression()"},
        )
        save_test_predictions("baseline", baseline, X_test, y_test)
        save_model(baseline, model_path, meta={"name": "baseline", **cv, "test_macro_f1": baseline_metrics["macro_f1"]})

    return {
        "dummy": dummy,
        "baseline": baseline,
        "dummy_metrics": dummy_metrics,
        "baseline_metrics": {**baseline_metrics, **cv},
        "split": (X_train, X_test, y_train, y_test),
    }


def main(config_path: str) -> None:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    df = load_processed(config.ROOT / cfg["input_path"])
    train_baseline(df, model_path=config.ROOT / cfg["model_path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение baseline-модели тональности.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="JSON с путями input_path и model_path.")
    args = parser.parse_args()
    main(args.config)
