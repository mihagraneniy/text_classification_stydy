import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.models.evaluate import compute_metrics, split_data  # noqa: E402
from finnews_sentiment.models.train_baseline import save_model, train_baseline  # noqa: E402


def toy_df(n_per_class: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append((f"Operating profit fell {i} % and sales decreased sharply", 0))
        rows.append((f"The company will hold its meeting in city number {i}", 1))
        rows.append((f"Net sales rose {i} % and profit increased strongly", 2))
    return pd.DataFrame(rows, columns=["text", "label"])


def test_compute_metrics_perfect_and_keys():
    m = compute_metrics([0, 1, 2, 1], [0, 1, 2, 1])
    assert m["macro_f1"] == 1.0 and m["accuracy"] == 1.0
    assert set(m["per_class"]) == {"negative", "neutral", "positive"}
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]


def test_split_is_deterministic_and_stratified():
    df = toy_df()
    a = split_data(df)
    b = split_data(df)
    assert list(a[1].index) == list(b[1].index)
    assert a[3].value_counts().nunique() == 1  # классы в test поровну, как и в исходных данных


def test_train_baseline_on_toy_data(tmp_path):
    result = train_baseline(toy_df(), save=False)
    assert result["baseline_metrics"]["macro_f1"] > 0.9
    assert result["dummy_metrics"]["macro_f1"] < 0.5
    # Модель принимает сырой текст: очистка встроена в пайплайн
    assert result["baseline"].predict(["Net sales ROSE 12.5 % ."])[0] == 2

    path = save_model(result["baseline"], tmp_path / "m.joblib")
    assert path.exists()
