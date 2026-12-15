import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.models import error_analysis as ea  # noqa: E402
from finnews_sentiment.models.evaluate import compute_metrics, predictions_frame  # noqa: E402
from finnews_sentiment.models.train_improved import word_char_union  # noqa: E402


def toy_df(n_per_class: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append((f"Operating profit fell {i} % and sales decreased sharply", 0))
        rows.append((f"The company will hold its meeting in city number {i}", 1))
        rows.append((f"Net sales rose {i} % and profit increased strongly", 2))
    return pd.DataFrame(rows, columns=["text", "label"])


@pytest.fixture(scope="module")
def fitted():
    df = toy_df()
    model = Pipeline([("features", word_char_union()), ("clf", LogisticRegression(max_iter=1000))])
    model.fit(df["text"], df["label"])
    return model


def toy_pred() -> pd.DataFrame:
    return pd.DataFrame({
        "text": [
            "Sales decreased to EUR 5 mn from EUR 7 mn",
            "Unit costs fell by 6.4 percent",
            "The company is based in Helsinki",
            "Profit rose 10 %",
        ],
        "true": [0, 2, 1, 2],
        "pred": [2, 0, 1, 2],
        "true_name": ["negative", "positive", "neutral", "positive"],
        "pred_name": ["positive", "negative", "neutral", "positive"],
        "proba_negative": [0.2, 0.7, 0.1, 0.05],
        "proba_neutral": [0.1, 0.1, 0.8, 0.05],
        "proba_positive": [0.7, 0.2, 0.1, 0.9],
    })


def test_categorize_flags():
    cats = ea.categorize([
        "Sales decreased to EUR 5 mn from EUR 7 mn",
        "Unit costs fell by 6.4 percent",
        "The company is based in Helsinki",
        "The deal does n't include the plant",
        "Profit rose , but costs increased",
    ])
    assert cats.loc[0, "comparison"] and cats.loc[0, "decrease_word"] and cats.loc[0, "has_number"]
    assert cats.loc[1, "polarity_flip"] and not cats.loc[1, "comparison"]
    assert cats.loc[2, "no_cue"] and not cats.loc[2, "has_number"]
    assert cats.loc[3, "negation"]
    assert cats.loc[4, "increase_word"] and not cats.loc[4, "mixed_direction"]
    assert not cats.loc[0, "increase_word"]  # "from" / "to" не считаются словами роста


def test_category_summary_and_errors():
    pred = toy_pred()
    summary = ea.category_summary(pred)
    assert summary.loc["ALL", "n_errors"] == 2
    assert summary.loc["ALL", "error_rate"] == 0.5
    assert summary.loc["polarity_flip", "n_errors"] == 1

    errors = ea.errors_table(pred)
    assert len(errors) == 2
    assert set(errors["error_type"]) == {"negative → positive", "positive → negative"}
    assert errors["confidence"].tolist() == [0.7, 0.7]
    assert ea.error_pairs(pred).sum() == 2
    assert len(ea.examples_by_type(errors, n=1)) == 2


def test_confidence_summary():
    conf = ea.confidence_summary(toy_pred(), thresholds=(0.5, 0.85))
    assert conf.loc[0.5, "coverage"] == 1.0
    assert conf.loc[0.85, "coverage"] == 0.25
    assert conf.loc[0.85, "accuracy"] == 1.0


def test_top_features_and_explain(fitted):
    top = ea.top_features(fitted, n=5, kind="word")
    assert set(top["sentiment"]) == {"negative", "neutral", "positive"}
    assert (top["kind"] == "word").all()
    neg_words = set(top[top["sentiment"] == "negative"]["feature"])
    assert any(w in f for f in neg_words for w in ("fell", "decreas", "sharply", "operating"))

    wide = ea.top_features_wide(fitted, n=3)
    assert list(wide.columns) == ["negative", "neutral", "positive"] and len(wide) == 3

    expl = ea.explain_text(fitted, "Operating profit fell 5 % and sales decreased", n=5)
    assert len(expl) == 5
    assert expl["contribution_negative"].iloc[0] > 0

    expl_err = ea.explain_text(fitted, "Operating profit fell 5 %", true_label=2, n=3)
    assert "pred_minus_true" in expl_err.columns


def test_plots_and_report(tmp_path, fitted):
    df = toy_df(5)
    pred = predictions_frame(fitted, df["text"], df["label"])
    pred.loc[pred.index[0], "pred"] = 2  # искусственная ошибка
    pred.loc[pred.index[0], "pred_name"] = "positive"
    metrics = compute_metrics(pred["true"], pred["pred"])

    ea.plot_confusion_matrices(metrics["confusion_matrix"], save_path=tmp_path / "cm.png")
    ea.plot_confidence(pred, save_path=tmp_path / "conf.png")
    assert (tmp_path / "cm.png").exists() and (tmp_path / "conf.png").exists()

    report = ea.build_report(
        metrics, ea.error_pairs(pred), ea.category_summary(pred), ea.errors_table(pred),
        top_words=ea.top_features_wide(fitted, n=3), conclusions="Тестовый вывод",
    )
    assert "## Confusion matrix" in report and "Тестовый вывод" in report
    path = ea.save_report(report, tmp_path / "error_analysis.md")
    assert path.read_text(encoding="utf-8").startswith("# Error analysis")


def test_evaluate_noisy_excludes_train(monkeypatch, fitted):
    allagree = toy_df(10)
    extra = pd.DataFrame({"text": ["Profit rose 99 % this year", "Sales fell 99 % this year"], "label": [2, 0]})
    noisy = pd.concat([allagree, extra], ignore_index=True)
    monkeypatch.setattr(ea, "load_phrasebank", lambda name: allagree if name == "sentences_allagree" else noisy)

    train_texts = allagree["text"].iloc[:20]
    table, preds = ea.evaluate_noisy(fitted, train_texts)
    assert table["n"].tolist() == [len(noisy) - 20, 2]
    assert len(preds) == 2


def test_existing_conclusions(tmp_path):
    path = tmp_path / "r.md"
    assert ea.existing_conclusions(path) == ""
    path.write_text("# Report\n\n## Метрики\n...\n\n## Выводы\nМодель ошибается на сравнениях.\n", encoding="utf-8")
    assert ea.existing_conclusions(path) == "Модель ошибается на сравнениях."
