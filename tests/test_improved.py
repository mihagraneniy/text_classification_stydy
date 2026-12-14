import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.models.train_improved import (  # noqa: E402
    make_experiments,
    run_experiments,
    select_best,
    to_markdown,
)


def toy_df(n_per_class: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append((f"Operating profit fell {i} % and sales decreased sharply", 0))
        rows.append((f"The company will hold its meeting in city number {i}", 1))
        rows.append((f"Net sales rose {i} % and profit increased strongly", 2))
    return pd.DataFrame(rows, columns=["text", "label"])


def test_experiment_names_unique_and_baseline_first():
    names = [e.name for e in make_experiments()]
    assert names[0] == "baseline"
    assert len(names) == len(set(names))
    assert len(names) >= 4  # baseline + минимум 3 улучшения


def test_run_experiments_subset():
    table, fitted = run_experiments(toy_df(), only=["baseline", "lr_balanced", "complement_nb"])
    assert list(table.index) == ["baseline", "lr_balanced", "complement_nb"]
    assert (table["cv_macro_f1"] > 0.9).all()
    assert table.loc["baseline", "cv_macro_f1_delta_%"] == 0
    assert select_best(table) in table.index
    assert set(fitted) == set(table.index)
    assert to_markdown(table[["cv_macro_f1", "cv_macro_f1_delta_%"]]).startswith("| name |")
