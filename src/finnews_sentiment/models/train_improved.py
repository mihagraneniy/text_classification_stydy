"""День 4: попытки улучшить baseline и выбор лучшей модели.

Каждый эксперимент меняет что-то одно относительно baseline (или комбинирует
то, что помогло). Сравнение — по macro F1 на 5-fold CV внутри train
(тот же split и те же фолды, что у baseline). Лучший вариант выбирается по CV,
обучается на всём train и один раз оценивается на test.

Запуск из корня репо:
    python -m finnews_sentiment.models.train_improved
    python -m finnews_sentiment.models.train_improved --only baseline lr_balanced
"""
import argparse
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from finnews_sentiment import config
from finnews_sentiment.features.preprocess import clean_text
from finnews_sentiment.models.evaluate import (
    compute_metrics,
    cross_val_macro_f1,
    load_metrics,
    load_processed,
    print_report,
    save_metrics,
    save_test_predictions,
    split_data,
)
from finnews_sentiment.models.train_baseline import build_baseline_pipeline, save_model

RS = config.RANDOM_STATE
BEST_MODEL_PATH = config.MODELS_DIR / "best_model.joblib"


# ------------------------------------------------------------------ признаки

def word_tfidf(ngram_range=(1, 2), preprocessor=clean_text, **kwargs) -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=preprocessor, ngram_range=ngram_range, **kwargs)


def char_tfidf(ngram_range=(2, 5), **kwargs) -> TfidfVectorizer:
    """Символьные n-граммы внутри слов: устойчивы к словоформам (decrease/decreased/decreasing)."""
    return TfidfVectorizer(
        preprocessor=clean_text, analyzer="char_wb", ngram_range=ngram_range, min_df=2, sublinear_tf=True, **kwargs
    )


def word_char_union() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", word_tfidf(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", char_tfidf()),
        ]
    )


def balanced_lr(C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=RS)


# ------------------------------------------------------------------ эксперименты

@dataclass
class Experiment:
    name: str
    group: str          # что именно меняем: веса классов / признаки / модель / гиперпараметры
    description: str
    model: object


def make_experiments() -> List[Experiment]:
    """Список экспериментов. Порядок: baseline → по одному изменению → комбинации → подбор гиперпараметров."""
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RS)
    return [
        Experiment(
            "baseline", "—", "TF-IDF(1,2) + LogReg (день 3)",
            build_baseline_pipeline(),
        ),
        Experiment(
            "lr_balanced", "веса классов", "baseline + class_weight='balanced'",
            Pipeline([("tfidf", word_tfidf()), ("clf", balanced_lr())]),
        ),
        Experiment(
            "keep_numbers", "preprocessing", "как lr_balanced, но числа не заменяются на 'num'",
            Pipeline([("tfidf", word_tfidf(preprocessor=partial(clean_text, replace_numbers=False))), ("clf", balanced_lr())]),
        ),
        Experiment(
            "ngram_13_sublinear", "vectorizer / n-gram", "TF-IDF(1,3), sublinear_tf, min_df=2 + balanced LogReg",
            Pipeline([("tfidf", word_tfidf(ngram_range=(1, 3), sublinear_tf=True, min_df=2)), ("clf", balanced_lr())]),
        ),
        Experiment(
            "word_char_lr", "vectorizer / n-gram", "слова(1,2) + символы char_wb(2,5) + balanced LogReg",
            Pipeline([("features", word_char_union()), ("clf", balanced_lr())]),
        ),
        Experiment(
            "complement_nb", "другая модель", "TF-IDF(1,2) + ComplementNB (рассчитан на дисбаланс)",
            Pipeline([("tfidf", word_tfidf()), ("clf", ComplementNB())]),
        ),
        Experiment(
            "word_char_svc", "другая модель", "слова + символы + LinearSVC (balanced, калибровка для вероятностей)",
            Pipeline(
                [
                    ("features", word_char_union()),
                    ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=RS), cv=3)),
                ]
            ),
        ),
        Experiment(
            "word_char_lr_tuned", "гиперпараметры", "word_char_lr + подбор C ∈ {0.3, 1, 3, 10, 30} (GridSearchCV внутри train)",
            GridSearchCV(
                Pipeline([("features", word_char_union()), ("clf", balanced_lr())]),
                param_grid={"clf__C": [0.3, 1, 3, 10, 30]},
                scoring="f1_macro",
                cv=inner_cv,
            ),
        ),
    ]


# ------------------------------------------------------------------ запуск

def run_experiments(
    df: pd.DataFrame,
    experiments: Optional[Sequence[Experiment]] = None,
    only: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Для каждого эксперимента: CV macro F1 на train, обучение на train, метрики на test.

    Возвращает таблицу сравнения и словарь обученных моделей.
    Test считается для всех ради наглядной таблицы, но выбор лучшего — только по CV.
    """
    X_train, X_test, y_train, y_test = split_data(df)
    experiments = experiments or make_experiments()
    if only:
        experiments = [e for e in experiments if e.name in only]

    rows, fitted = [], {}
    for exp in experiments:
        start = time.time()
        cv = cross_val_macro_f1(exp.model, X_train, y_train)
        model = exp.model.fit(X_train, y_train)
        m = compute_metrics(y_test, model.predict(X_test))
        fitted[exp.name] = model

        row = {
            "name": exp.name,
            "group": exp.group,
            "description": exp.description,
            "cv_macro_f1": cv["cv_macro_f1_mean"],
            "cv_std": cv["cv_macro_f1_std"],
            "test_macro_f1": m["macro_f1"],
            "test_accuracy": m["accuracy"],
            **{f"f1_{c}": v["f1"] for c, v in m["per_class"].items()},
            "recall_negative": m["per_class"]["negative"]["recall"],
            "best_params": str(getattr(model, "best_params_", "")),
            "seconds": round(time.time() - start, 1),
        }
        rows.append(row)
        print(f"{exp.name:<22} CV {row['cv_macro_f1']:.4f} ± {row['cv_std']:.4f} | test {row['test_macro_f1']:.4f} | {row['seconds']}s")

    table = pd.DataFrame(rows).set_index("name")
    if "baseline" in table.index:
        for col in ["cv_macro_f1", "test_macro_f1"]:
            base = table.loc["baseline", col]
            table[f"{col}_delta_%"] = ((table[col] - base) / base * 100).round(1)
    return table, fitted


def select_best(table: pd.DataFrame) -> str:
    """Лучший вариант — максимальный macro F1 на CV (test в выборе не участвует)."""
    return table["cv_macro_f1"].idxmax()


def _drop_stop_words_attr(model) -> None:
    """TfidfVectorizer хранит все отброшенные (min_df) термины в stop_words_ — для inference не нужно, а файл раздувает."""
    for obj in [model, getattr(model, "best_estimator_", None)]:
        if obj is None or not hasattr(obj, "steps"):
            continue
        for _, step in obj.steps:
            parts = [t for _, t in step.transformer_list] if isinstance(step, FeatureUnion) else [step]
            for p in parts:
                if hasattr(p, "stop_words_"):
                    p.stop_words_ = None


def to_markdown(table: pd.DataFrame) -> str:
    """Простая markdown-таблица (без зависимости от tabulate)."""
    header = "| " + " | ".join([table.index.name or ""] + list(table.columns)) + " |"
    sep = "|" + "---|" * (len(table.columns) + 1)
    lines = [header, sep]
    for idx, row in table.iterrows():
        cells = [
            f"{v:+.1f}" if col.endswith("%") else f"{v:.4f}" if isinstance(v, float) else str(v)
            for col, v in row.items()
        ]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def save_comparison(table: pd.DataFrame, out_dir=config.METRICS_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "comparison.csv")

    cols = ["description", "cv_macro_f1", "cv_std", "cv_macro_f1_delta_%", "test_macro_f1", "test_macro_f1_delta_%",
            "f1_negative", "f1_neutral", "f1_positive"]
    cols = [c for c in cols if c in table.columns]
    md = to_markdown(table[cols].sort_values("cv_macro_f1", ascending=False))
    (out_dir / "comparison.md").write_text(
        "# Сравнение моделей (день 4)\n\nВыбор лучшей — по macro F1 на 5-fold CV внутри train; "
        "test (452 текста) — для итоговой оценки.\n\n" + md + "\n",
        encoding="utf-8",
    )
    print(f"Таблица сравнения: {out_dir / 'comparison.md'}")


def plot_comparison(table: pd.DataFrame, save_path=None) -> None:
    """Macro F1 на CV (с разбросом по фолдам) и на test для каждого эксперимента."""
    t = table.sort_values("cv_macro_f1")
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.5))
    y = range(len(t))
    ax.barh([i - 0.2 for i in y], t["cv_macro_f1"], height=0.4, xerr=t["cv_std"], label="CV на train (± std)")
    ax.barh([i + 0.2 for i in y], t["test_macro_f1"], height=0.4, label="test")
    ax.set_yticks(list(y))
    ax.set_yticklabels(t.index)
    if "baseline" in t.index:
        ax.axvline(t.loc["baseline", "cv_macro_f1"], color="gray", ls="--", lw=1)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Macro F1")
    ax.set_title("Сравнение улучшений с baseline")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"График сохранён: {save_path}")
    plt.show()


def save_best(name: str, table: pd.DataFrame, fitted: Dict[str, object], df: pd.DataFrame, path=BEST_MODEL_PATH) -> Dict:
    """Сохраняет лучшую модель (уже обученную на train), её метрики и предсказания на test."""
    _, X_test, _, y_test = split_data(df)
    model = fitted[name]
    model = getattr(model, "best_estimator_", model)  # у GridSearchCV сохраняем сам подобранный пайплайн
    y_pred = model.predict(X_test)
    print_report(y_test, y_pred, title=f"Лучшая модель: {name} — test")

    metrics = compute_metrics(y_test, y_pred)
    row = table.loc[name]
    extra = {
        "experiment": name,
        "model": row["description"],
        "cv_macro_f1_mean": float(row["cv_macro_f1"]),
        "cv_macro_f1_std": float(row["cv_std"]),
        "best_params": row["best_params"],
    }
    save_metrics("best_model", metrics, extra=extra)
    save_test_predictions("best_model", model, X_test, y_test)

    _drop_stop_words_attr(model)
    save_model(model, path, meta={"name": name, **extra, "test_macro_f1": metrics["macro_f1"]})
    return metrics


def main(only: Optional[List[str]] = None) -> None:
    df = load_processed(config.PROCESSED_CSV)
    table, fitted = run_experiments(df, only=only)
    save_comparison(table)
    best = select_best(table)
    print(f"\nЛучший по CV: {best}")
    save_best(best, table, fitted, df)

    try:
        base = load_metrics("baseline")["macro_f1"]
        print(f"Baseline test macro F1 (день 3): {base:.4f}")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Эксперименты по улучшению baseline.")
    parser.add_argument("--only", nargs="*", help="Запустить только эти эксперименты (по имени).")
    args = parser.parse_args()
    main(args.only)
