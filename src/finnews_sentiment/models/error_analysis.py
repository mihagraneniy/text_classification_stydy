"""Error analysis лучшей модели (день 5).

Что умеет модуль:
- таблица ошибок на test (с уверенностью модели и типом ошибки "true → pred");
- confusion matrix (абсолютная и нормированная по строкам) и распределение уверенности;
- категории ошибок по простым правилам (сравнение чисел, слова роста/падения,
  издержки/убытки, отрицания, нет явных слов тональности) — где модель ошибается чаще;
- самые весомые признаки каждого класса и разбор отдельного текста по вкладам признаков;
- проверка на более шумной разметке PhraseBank (sentences_66agree);
- отчёт reports/error_analysis.md.

Запуск из корня репо:
    python -m finnews_sentiment.models.error_analysis
    python -m finnews_sentiment.models.error_analysis --no-noisy   # без скачивания 66agree
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from finnews_sentiment import config
from finnews_sentiment.data.load_data import load_phrasebank
from finnews_sentiment.features.preprocess import ID2LABEL, _dedup_key, prepare_dataset
from finnews_sentiment.models.evaluate import (
    LABEL_IDS,
    LABEL_NAMES,
    compute_metrics,
    load_processed,
    predictions_frame,
    split_data,
)
from finnews_sentiment.models.train_baseline import load_model

BEST_MODEL_PATH = config.MODELS_DIR / "best_model.joblib"
REPORT_PATH = config.REPORTS_DIR / "error_analysis.md"
NOISY_CONFIG = "sentences_66agree"

# ------------------------------------------------------------------ категории ошибок
# Правила грубые и намеренно простые: их задача — показать, в каких типах текстов
# модель ошибается чаще среднего, а не идеально разметить каждый текст.

CATEGORY_PATTERNS: Dict[str, str] = {
    "comparison": (
        r"\bfrom\b.+\bto\b|\bto\b.+\bfrom\b|\bcompared (?:with|to)\b|\bversus\b|\bvs\.?\s|\bagainst\b"
        r"|\byear (?:earlier|ago)\b|\b(?:corresponding|same|previous) (?:period|quarter|year)\b|\blast year\b"
    ),
    "decrease_word": (
        r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|slid\w*|slump\w*|plung\w*|down|lower\w*"
        r"|cut\w*|reduc\w*|shr[iau]nk\w*|weak\w*|lost|loss\w*|negative)\b"
    ),
    "increase_word": (
        r"\b(?:increas\w*|ris(?:e|es|en|ing)|rose|gr[eo]w\w*|up|higher|improv\w*|gain\w*|jump\w*"
        r"|climb\w*|widen\w*|strong\w*|record|boost\w*|expand\w*)\b"
    ),
    "cost_or_loss": r"\b(?:costs?|expenses?|expenditures?|loss(?:es)?|debts?|deficit|losses)\b",
    "negation": r"\b(?:not|no|without|never|nor|cannot)\b|n't\b",
    "has_number": r"\d",
}

CATEGORY_DESCRIPTIONS: Dict[str, str] = {
    "comparison": "сравнение двух величин/периодов (from … to, compared with, year earlier)",
    "decrease_word": "есть слово падения (fell, declined, loss, cut …)",
    "increase_word": "есть слово роста (rose, increased, up, record …)",
    "mixed_direction": "есть и слово роста, и слово падения",
    "polarity_flip": "издержки/убытки + направление (costs fell = хорошо, loss widened = плохо)",
    "no_cue": "нет ни слова роста, ни слова падения — тональность неявная",
    "cost_or_loss": "упомянуты издержки, убытки, долг",
    "negation": "есть отрицание (not, no, without, n't)",
    "has_number": "есть числа",
}

_COMPILED = {name: re.compile(p, flags=re.IGNORECASE) for name, p in CATEGORY_PATTERNS.items()}


def categorize(texts: Iterable[str]) -> pd.DataFrame:
    """Для каждого текста — набор булевых флагов категорий (текст может попасть в несколько)."""
    texts = pd.Series(list(texts), dtype="object").fillna("").astype(str)
    flags = pd.DataFrame({name: texts.map(lambda t, rx=rx: bool(rx.search(t))) for name, rx in _COMPILED.items()})
    flags["mixed_direction"] = flags["decrease_word"] & flags["increase_word"]
    flags["polarity_flip"] = flags["cost_or_loss"] & (flags["decrease_word"] | flags["increase_word"])
    flags["no_cue"] = ~(flags["decrease_word"] | flags["increase_word"])
    order = [
        "comparison", "decrease_word", "increase_word", "mixed_direction",
        "polarity_flip", "no_cue", "cost_or_loss", "negation", "has_number",
    ]
    return flags[order]


def _is_error(pred_df: pd.DataFrame) -> pd.Series:
    return pred_df["true"].astype(int) != pred_df["pred"].astype(int)


def category_summary(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Доля ошибок внутри каждой категории и во сколько раз она выше средней (lift)."""
    cats = categorize(pred_df["text"]).set_axis(pred_df.index)
    err = _is_error(pred_df)
    overall = float(err.mean())
    rows = []
    for name in cats.columns:
        mask = cats[name]
        n, n_err = int(mask.sum()), int((mask & err).sum())
        rate = n_err / n if n else np.nan
        rows.append({
            "category": name,
            "description": CATEGORY_DESCRIPTIONS[name],
            "n_test": n,
            "n_errors": n_err,
            "error_rate": round(rate, 3) if n else np.nan,
            "share_of_errors": round(n_err / err.sum(), 3) if err.sum() else np.nan,
            "lift": round(rate / overall, 2) if n and overall else np.nan,
        })
    rows.append({
        "category": "ALL", "description": "весь test", "n_test": len(pred_df), "n_errors": int(err.sum()),
        "error_rate": round(overall, 3), "share_of_errors": 1.0, "lift": 1.0,
    })
    return pd.DataFrame(rows).set_index("category")


# ------------------------------------------------------------------ ошибки

def errors_table(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Только ошибочные предсказания: тип ошибки, уверенность, категории. Самые уверенные — сверху."""
    err = pred_df[_is_error(pred_df)].copy()
    err["error_type"] = err["true_name"] + " → " + err["pred_name"]
    proba_cols = [f"proba_{name}" for name in LABEL_NAMES if f"proba_{name}" in err.columns]
    if err.empty:
        extra = ["confidence", "proba_true"] if proba_cols else []
        return err.reindex(columns=["text", "true_name", "pred_name", "error_type"] + extra + ["categories"])
    if proba_cols:
        err["confidence"] = err.apply(lambda r: r[f"proba_{r['pred_name']}"], axis=1)
        err["proba_true"] = err.apply(lambda r: r[f"proba_{r['true_name']}"], axis=1)
    cats = categorize(err["text"]).set_axis(err.index)
    err["categories"] = cats.apply(lambda r: ", ".join(c for c in cats.columns if r[c]), axis=1)
    cols = ["text", "true_name", "pred_name", "error_type"] + (["confidence", "proba_true"] if proba_cols else []) + ["categories"]
    sort_col = "confidence" if proba_cols else "error_type"
    return err[cols].sort_values(sort_col, ascending=False)


def error_pairs(pred_df: pd.DataFrame) -> pd.Series:
    """Сколько ошибок каждого типа (negative → positive и т.д.)."""
    err = pred_df[_is_error(pred_df)]
    return (err["true_name"] + " → " + err["pred_name"]).value_counts().rename("n_errors")


def examples_by_type(errors: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """По n самых уверенных ошибок каждого типа."""
    return errors.groupby("error_type", group_keys=False, sort=False).head(n).sort_values(["error_type"], kind="stable")


def confidence_summary(pred_df: pd.DataFrame, thresholds: Sequence[float] = (0.5, 0.7, 0.9)) -> pd.DataFrame:
    """Сколько примеров модель предсказывает с уверенностью ≥ порога и насколько там точна."""
    proba_cols = [f"proba_{name}" for name in LABEL_NAMES]
    conf = pred_df[proba_cols].max(axis=1)
    correct = ~_is_error(pred_df)
    rows = []
    for t in thresholds:
        mask = conf >= t
        rows.append({
            "threshold": t,
            "coverage": round(float(mask.mean()), 3),
            "accuracy": round(float(correct[mask].mean()), 4) if mask.any() else np.nan,
            "n_errors": int((~correct & mask).sum()),
        })
    return pd.DataFrame(rows).set_index("threshold")


# ------------------------------------------------------------------ графики

def plot_confusion_matrices(cm, labels: Sequence[str] = LABEL_NAMES, title: str = "", save_path=None) -> None:
    """Две матрицы рядом: количество и доля от истинного класса (по строкам = recall)."""
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, data, fmt, sub in [(axes[0], cm, "d", "количество"), (axes[1], norm, ".2f", "доля от истинного класса")]:
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = format(data[i, j], fmt)
                ax.text(j, i, val, ha="center", va="center", color="white" if norm[i, j] > 0.6 else "black", fontsize=12)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("предсказано")
        ax.set_ylabel("истинный класс")
        ax.set_title(sub)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, save_path)


def plot_confidence(pred_df: pd.DataFrame, save_path=None) -> None:
    """Распределение уверенности модели для верных и ошибочных предсказаний."""
    import matplotlib.pyplot as plt

    conf = pred_df[[f"proba_{n}" for n in LABEL_NAMES]].max(axis=1)
    err = _is_error(pred_df)
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0.33, 1.0, 21)
    ax.hist(conf[~err], bins=bins, alpha=0.6, label=f"верно ({(~err).sum()})")
    ax.hist(conf[err], bins=bins, alpha=0.8, label=f"ошибки ({err.sum()})")
    ax.set_xlabel("уверенность модели (макс. вероятность)")
    ax.set_ylabel("число текстов")
    ax.set_title("Уверенность: верные предсказания и ошибки")
    ax.legend()
    fig.tight_layout()
    _finish(fig, save_path)


def _finish(fig, save_path) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"График сохранён: {save_path}")
    if "agg" in matplotlib.get_backend().lower():  # запуск из консоли без окна
        plt.close(fig)
    else:
        plt.show()


# ------------------------------------------------------------------ интерпретация

def _linear_coefs(clf):
    """Коэффициенты линейной модели: LogReg / LinearSVC, в т.ч. внутри CalibratedClassifierCV."""
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_), clf.classes_
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = np.mean([np.asarray(c.estimator.coef_) for c in clf.calibrated_classifiers_], axis=0)
        return coefs, clf.classes_
    raise TypeError(f"Нет линейных коэффициентов у {type(clf).__name__}")


def _feature_names(model) -> np.ndarray:
    return np.asarray(model[:-1].get_feature_names_out())


def _split_name(name: str):
    """'word__net sales' -> ('word', 'net sales'); у одиночного TfidfVectorizer префикса нет."""
    if "__" in name:
        kind, token = name.split("__", 1)
        return kind, token
    return "word", name


def top_features(model, n: int = 15, kind: Optional[str] = None) -> pd.DataFrame:
    """Самые весомые признаки каждого класса (по коэффициентам модели).

    kind: None — все признаки, "word" — только слова/биграммы, "char" — только символьные n-gram.
    """
    coefs, classes = _linear_coefs(model[-1])
    names = _feature_names(model)
    kinds = np.array([_split_name(x)[0] for x in names])
    tokens = np.array([_split_name(x)[1] for x in names])
    keep = np.ones(len(names), dtype=bool) if kind is None else kinds == kind
    rows = []
    for k, label in enumerate(classes):
        idx = np.where(keep)[0]
        best = idx[np.argsort(coefs[k, idx])[::-1][:n]]
        for rank, i in enumerate(best, 1):
            rows.append({"sentiment": ID2LABEL[int(label)], "rank": rank, "kind": kinds[i], "feature": tokens[i], "weight": round(float(coefs[k, i]), 3)})
    return pd.DataFrame(rows)


def top_features_wide(model, n: int = 15, kind: Optional[str] = "word") -> pd.DataFrame:
    """То же, что top_features, но таблицей «ранг × класс» — удобно смотреть глазами."""
    long = top_features(model, n=n, kind=kind)
    long["cell"] = long["feature"] + " (" + long["weight"].map("{:.2f}".format) + ")"
    return long.pivot(index="rank", columns="sentiment", values="cell")[[ID2LABEL[i] for i in LABEL_IDS]]


def explain_text(model, text: str, true_label: Optional[int] = None, n: int = 10, kind: Optional[str] = None) -> pd.DataFrame:
    """Какие признаки текста сильнее всего толкали модель к предсказанному классу.

    contribution_<класс> = tf-idf признака × вес признака для класса.
    Если передан true_label, сортируем по разнице «предсказанный − истинный»:
    это признаки, из-за которых модель выбрала не тот класс.
    """
    coefs, classes = _linear_coefs(model[-1])
    classes = [int(c) for c in classes]
    names = _feature_names(model)
    x = model[:-1].transform([text]).tocsr()
    idx, vals = x.indices, x.data
    pred = int(model.predict([text])[0])

    out = pd.DataFrame({"kind": [_split_name(names[i])[0] for i in idx], "feature": [_split_name(names[i])[1] for i in idx]})
    for k, label in enumerate(classes):
        out[f"contribution_{ID2LABEL[label]}"] = vals * coefs[k, idx]
    if kind is not None:
        out = out[out["kind"] == kind]

    pred_col = f"contribution_{ID2LABEL[pred]}"
    if true_label is not None and int(true_label) != pred:
        out["pred_minus_true"] = out[pred_col] - out[f"contribution_{ID2LABEL[int(true_label)]}"]
        out = out.sort_values("pred_minus_true", ascending=False)
    else:
        out = out.sort_values(pred_col, ascending=False)
    return out.head(n).round(4).reset_index(drop=True)


# ------------------------------------------------------------------ шумная разметка (66agree)

def evaluate_noisy(model, train_texts: Iterable[str], config_name: str = NOISY_CONFIG):
    """Проверка на sentences_66agree — предложениях, где согласны ≥ 66% разметчиков.

    allagree ⊂ 66agree, поэтому сначала убираем тексты, на которых модель училась (train allagree).
    Считаем две выборки:
    - «66agree без train» — всё, что модель не видела (включая наш test allagree);
    - «только спорные» — предложения, которых нет в allagree (разметчики не были единогласны).
    Возвращает (таблица метрик, предсказания на «спорных»).
    """
    noisy = prepare_dataset(load_phrasebank(config_name), verbose=False)
    keys = _dedup_key(noisy["text"])
    train_keys = set(_dedup_key(pd.Series(list(train_texts))))
    allagree_keys = set(_dedup_key(load_phrasebank("sentences_allagree")["text"]))

    unseen = noisy[~keys.isin(train_keys).values]
    disputed = noisy[~keys.isin(allagree_keys).values]

    rows, preds = [], None
    for name, part in [(f"{config_name} без train", unseen), ("только спорные (нет в allagree)", disputed)]:
        if part.empty:
            continue
        p = predictions_frame(model, part["text"], part["label"])
        m = compute_metrics(p["true"], p["pred"])
        rows.append({
            "subset": name,
            "n": len(part),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            **{f"f1_{c}": m["per_class"][c]["f1"] for c in LABEL_NAMES},
            "confusion_matrix": m["confusion_matrix"],
        })
        preds = p if name.startswith("только") else preds
    return pd.DataFrame(rows).set_index("subset"), preds


# ------------------------------------------------------------------ отчёт

def _md(df: pd.DataFrame, index: bool = True) -> str:
    """DataFrame -> markdown-таблица (без зависимости от tabulate)."""
    d = df.reset_index() if index else df

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.3f}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def build_report(
    metrics: Dict,
    pairs: pd.Series,
    cat_summary: pd.DataFrame,
    errors: pd.DataFrame,
    noisy: Optional[pd.DataFrame] = None,
    top_words: Optional[pd.DataFrame] = None,
    conclusions: str = "",
    model_name: str = "best_model",
    n_examples: int = 3,
) -> str:
    cm = pd.DataFrame(metrics["confusion_matrix"], index=[f"true {n}" for n in LABEL_NAMES], columns=[f"pred {n}" for n in LABEL_NAMES])
    per_class = pd.DataFrame(metrics["per_class"]).T
    ex = examples_by_type(errors, n=n_examples)
    ex_cols = [c for c in ["error_type", "confidence", "text", "categories"] if c in ex.columns]

    parts = [
        f"# Error analysis — {model_name}",
        "",
        "Сгенерировано `python -m finnews_sentiment.models.error_analysis` (ноутбук `notebooks/05_error_analysis.ipynb`).",
        "",
        "## Метрики на test",
        f"Accuracy **{metrics['accuracy']:.4f}**, macro F1 **{metrics['macro_f1']:.4f}**, ошибок: **{len(errors)}** из {int(cm.values.sum())}.",
        "",
        _md(per_class),
        "",
        "## Confusion matrix",
        "![confusion matrix](figures/confusion_matrix.png)",
        "",
        _md(cm),
        "",
        "## Типы ошибок",
        _md(pairs.to_frame()),
        "",
        "## Категории текстов: где модель ошибается чаще",
        "`lift` — во сколько раз доля ошибок в категории выше средней по test.",
        "",
        _md(cat_summary),
        "",
        f"## Примеры ошибок (до {n_examples} самых уверенных на каждый тип)",
        _md(ex[ex_cols], index=False),
        "",
    ]
    if top_words is not None:
        parts += ["## Самые весомые слова каждого класса", _md(top_words), ""]
    if noisy is not None and not noisy.empty:
        parts += [
            f"## Проверка на более шумной разметке ({NOISY_CONFIG})",
            _md(noisy.drop(columns=["confusion_matrix"], errors="ignore")),
            "",
        ]
    if conclusions:
        parts += ["## Выводы", conclusions.strip(), ""]
    return "\n".join(parts)


def existing_conclusions(path=REPORT_PATH) -> str:
    """Раздел «Выводы» из уже сохранённого отчёта (их пишет ноутбук 05) — чтобы консольный запуск их не затёр."""
    path = Path(path)
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    marker = "\n## Выводы\n"
    return text.split(marker, 1)[1].strip() if marker in text else ""


def save_report(text: str, path=REPORT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Отчёт сохранён: {path}")
    return path


# ------------------------------------------------------------------ полный прогон

def run_error_analysis(model_path=BEST_MODEL_PATH, noisy: bool = True, conclusions: str = "", show: bool = True) -> Dict:
    """Весь error analysis одной функцией: сохраняет таблицы, графики, метрики 66agree и отчёт."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    model, meta = load_model(model_path)
    df = load_processed(config.PROCESSED_CSV)
    X_train, X_test, _, y_test = split_data(df)

    pred = predictions_frame(model, X_test, y_test)
    metrics = compute_metrics(pred["true"], pred["pred"])
    errors = errors_table(pred)
    pairs = error_pairs(pred)
    cats = category_summary(pred)
    words = top_features_wide(model, n=15, kind="word")

    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    errors.to_csv(config.PREDICTIONS_DIR / "best_model_errors.csv", index_label="row_id")
    plot_confusion_matrices(metrics["confusion_matrix"], title=f"{meta.get('name', 'best_model')} — test", save_path=config.FIGURES_DIR / "confusion_matrix.png")
    plot_confidence(pred, save_path=config.FIGURES_DIR / "confidence.png")

    noisy_table = None
    if noisy:
        try:
            noisy_table, _ = evaluate_noisy(model, X_train)
            config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
            (config.METRICS_DIR / "noisy_66agree.json").write_text(
                json.dumps(noisy_table.reset_index().to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:  # нет сети и т.п. — отчёт всё равно строим
            print(f"Проверка на {NOISY_CONFIG} пропущена: {exc}")

    conclusions = conclusions or existing_conclusions()
    report = build_report(metrics, pairs, cats, errors, noisy=noisy_table, top_words=words, conclusions=conclusions, model_name=meta.get("name", "best_model"))
    save_report(report)
    return {"model": model, "meta": meta, "pred": pred, "metrics": metrics, "errors": errors, "pairs": pairs, "categories": cats, "top_words": words, "noisy": noisy_table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Error analysis лучшей модели.")
    parser.add_argument("--model", default=str(BEST_MODEL_PATH), help="Путь к сохранённой модели (joblib).")
    parser.add_argument("--no-noisy", action="store_true", help="Не проверять на sentences_66agree (без скачивания).")
    args = parser.parse_args()
    res = run_error_analysis(args.model, noisy=not args.no_noisy, show=False)
    print(res["pairs"].to_string())
    print(res["categories"][["n_test", "n_errors", "error_rate", "lift"]].to_string())
    if res["noisy"] is not None:
        print(res["noisy"].drop(columns=["confusion_matrix"]).to_string())
