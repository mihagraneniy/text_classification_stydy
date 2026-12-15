"""Общие функции оценки: данные, split, метрики, сохранение результатов.

Используются и baseline (день 3), и улучшениями (день 4), и error analysis (день 5),
чтобы все модели сравнивались на одном и том же test set одними и теми же метриками.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from finnews_sentiment import config
from finnews_sentiment.features.preprocess import ID2LABEL, prepare_dataset

PathLike = Union[str, Path]
LABEL_IDS = sorted(ID2LABEL)
LABEL_NAMES = [ID2LABEL[i] for i in LABEL_IDS]


# ------------------------------------------------------------------ данные

def load_processed(path: PathLike = config.PROCESSED_CSV) -> pd.DataFrame:
    """Читает очищенный датасет (результат дня 2).

    Если файла нет — собирает его: скачивает сырые данные и прогоняет prepare_dataset.
    """
    path = Path(path)
    if not path.exists():
        from finnews_sentiment.data.load_data import load_phrasebank

        print(f"{path} не найден — собираю из сырых данных")
        raw = load_phrasebank(config.DATASET_CONFIG)
        df = prepare_dataset(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)


def split_data(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Стратифицированный train/test split. С параметрами по умолчанию всегда один и тот же.

    Возвращает X_train, X_test, y_train, y_test (pandas Series, индексы исходного df сохранены).
    """
    return train_test_split(
        df[text_col],
        df[label_col],
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_col],
    )


# ------------------------------------------------------------------ метрики

def compute_metrics(y_true, y_pred) -> Dict:
    """Accuracy, macro/weighted F1, метрики по классам и confusion matrix."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_IDS, zero_division=0
    )
    per_class = {
        ID2LABEL[label]: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for label, p, r, f, s in zip(LABEL_IDS, precision, recall, f1, support)
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=LABEL_IDS, zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", labels=LABEL_IDS, zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABEL_IDS).tolist(),
    }


def print_report(y_true, y_pred, title: str = "") -> None:
    if title:
        print(f"===== {title} =====")
    print(classification_report(y_true, y_pred, labels=LABEL_IDS, target_names=LABEL_NAMES, digits=4, zero_division=0))


def cross_val_macro_f1(
    model,
    X_train,
    y_train,
    folds: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, float]:
    """Macro F1 на кросс-валидации внутри train. По ней сравниваем варианты, test не трогаем."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(clone(model), X_train, y_train, cv=cv, scoring="f1_macro")
    return {"cv_macro_f1_mean": round(float(np.mean(scores)), 4), "cv_macro_f1_std": round(float(np.std(scores)), 4)}


# ------------------------------------------------------------------ сохранение

def save_metrics(name: str, metrics: Dict, extra: Optional[Dict] = None, out_dir: PathLike = config.METRICS_DIR) -> Path:
    """Сохраняет метрики модели в reports/metrics/<name>.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"name": name, "created_at": datetime.now().isoformat(timespec="seconds"), **(extra or {}), **metrics}
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Метрики сохранены: {path}")
    return path


def load_metrics(name: str, out_dir: PathLike = config.METRICS_DIR) -> Dict:
    return json.loads((Path(out_dir) / f"{name}.json").read_text(encoding="utf-8"))


def predictions_frame(model, X_test: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    """Таблица предсказаний: текст, истинный и предсказанный класс, вероятности, верно/неверно."""
    out = pd.DataFrame({"text": X_test.values, "true": y_test.values, "pred": model.predict(X_test)}, index=X_test.index)
    out["true_name"] = out["true"].map(ID2LABEL)
    out["pred_name"] = out["pred"].map(ID2LABEL)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        for i, label in enumerate(model.classes_):
            out[f"proba_{ID2LABEL[int(label)]}"] = proba[:, i].round(4)
    out["correct"] = out["true"] == out["pred"]
    return out


def save_test_predictions(
    name: str,
    model,
    X_test: pd.Series,
    y_test: pd.Series,
    out_dir: PathLike = config.PREDICTIONS_DIR,
) -> pd.DataFrame:
    """Сохраняет предсказания на test в reports/predictions/<name>_test.csv (нужно для error analysis)."""
    out = predictions_frame(model, X_test, y_test)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_test.csv"
    out.to_csv(path, index_label="row_id")
    print(f"Предсказания на test сохранены: {path}")
    return out
