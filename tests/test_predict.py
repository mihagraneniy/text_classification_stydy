import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.models import predict as P  # noqa: E402
from finnews_sentiment.models.train_baseline import save_model  # noqa: E402
from finnews_sentiment.models.train_improved import word_char_union  # noqa: E402


def toy_df(n_per_class: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append((f"Operating profit fell {i} % and sales decreased sharply", 0))
        rows.append((f"The company will hold its meeting in city number {i}", 1))
        rows.append((f"Net sales rose {i} % and profit increased strongly", 2))
    return pd.DataFrame(rows, columns=["text", "label"])


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    df = toy_df()
    model = Pipeline([("features", word_char_union()), ("clf", LogisticRegression(max_iter=1000))])
    model.fit(df["text"], df["label"])
    path = tmp_path_factory.mktemp("models") / "toy.joblib"
    save_model(model, path, meta={"name": "toy"})
    return path


def test_predict_output_format(model_path):
    res = P.predict(["Net sales rose 7 % and profit increased", "Operating profit fell and sales decreased"], model_path=model_path)
    assert [r["label"] for r in res] == ["positive", "negative"]
    r = res[0]
    assert set(r) == {"text", "label", "label_id", "confidence", "probs", "uncertain"}
    assert r["label_id"] == 2
    assert set(r["probs"]) == {"negative", "neutral", "positive"}
    assert abs(sum(r["probs"].values()) - 1) < 1e-3
    assert r["confidence"] == max(r["probs"].values())


def test_single_string_and_empty(model_path):
    assert len(P.predict("Net sales rose", model_path=model_path)) == 1
    res = P.predict(["", "   ", None, "!!!"], model_path=model_path)
    assert all(r["label"] is None and r["uncertain"] for r in res)
    with pytest.raises(TypeError):
        P.predict([123], model_path=model_path)


def test_preprocessing_applied_at_inference(model_path):
    """Сырой и уже «чистый» вариант одного текста дают одинаковый ответ: очистка внутри модели."""
    raw, clean = P.predict(["NET SALES ROSE 5 % !", "net sales rose 5%"], model_path=model_path)
    assert raw["probs"] == clean["probs"]


def test_threshold(model_path):
    text = "Net sales rose 7 % and profit increased"
    assert P.predict_one(text, model_path=model_path, threshold=0.0)["uncertain"] is False
    assert P.predict_one(text, model_path=model_path, threshold=1.01)["uncertain"] is True


def test_predict_df_and_file(model_path, tmp_path):
    src = tmp_path / "in.csv"
    pd.DataFrame({"text": ["Net sales rose", "Profit fell sharply", None]}).to_csv(src, index=False)
    out = P.predict_file(src, tmp_path / "out.csv", model_path=model_path)
    assert (tmp_path / "out.csv").exists()
    assert {"pred_label", "confidence", "uncertain", "proba_negative", "proba_neutral", "proba_positive"} <= set(out.columns)
    assert out["pred_label"].iloc[2] is None or pd.isna(out["pred_label"].iloc[2])
    with pytest.raises(KeyError):
        P.predict_df(pd.DataFrame({"headline": ["x"]}), model_path=model_path)


def test_cli(model_path, tmp_path, capsys):
    P.main(["--text", "Net sales rose 7 %", "--model", str(model_path), "--json"])
    res = json.loads(capsys.readouterr().out)
    assert res[0]["label"] == "positive"

    src = tmp_path / "in.csv"
    pd.DataFrame({"text": ["Profit fell sharply"]}).to_csv(src, index=False)
    P.main(["--input", str(src), "--output", str(tmp_path / "o.csv"), "--model", str(model_path)])
    assert "negative" in capsys.readouterr().out


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.predict("text", model_path=tmp_path / "nope.joblib")


@pytest.mark.skipif(not P.BEST_MODEL_PATH.exists(), reason="нет models/best_model.joblib")
def test_best_model_loads_and_predicts():
    res = P.predict(["Operating profit rose to EUR 12 mn from EUR 8 mn .", "Net sales fell by 20 % ."])
    assert [r["label"] for r in res] == ["positive", "negative"]


def test_results_frame(model_path):
    df = P.results_frame(P.predict(["Net sales rose", ""], model_path=model_path))
    assert list(df.columns) == ["text", "label", "confidence", "uncertain", "p_negative", "p_neutral", "p_positive"]
    assert df.loc[1, "label"] == "—"
