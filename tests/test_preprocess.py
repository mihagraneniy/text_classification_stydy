import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.features.preprocess import (  # noqa: E402
    clean_text,
    encode_labels,
    prepare_dataset,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn , representing 7.7 % of net sales .",
            "operating profit rose to eur num mn from eur num mn representing num percent of net sales",
        ),
        ("The company does n't expect growth .", "the company doesn't expect growth"),
        ("Kesko 's sales grew", "kesko's sales grew"),
        ("<b>Shares</b> fell   sharply!  See https://example.com", "shares fell sharply see"),
        ("Sales were not up in Q3 .", "sales were not up in q num"),
        ("", ""),
        (None, ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_keep_numbers():
    assert clean_text("Profit rose 5 %", replace_numbers=False) == "profit rose 5 percent"


def test_clean_text_is_idempotent():
    once = clean_text("Net sales decreased by 4.5 % to EUR 1,200 mn .")
    assert clean_text(once) == once


def test_encode_labels_strings_and_ints():
    assert encode_labels(pd.Series([" Positive", "negative", "NEUTRAL"])).tolist() == [2, 0, 1]
    assert encode_labels(pd.Series([0, 1, 2])).tolist() == [0, 1, 2]


def test_encode_labels_unknown():
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["positive", "bullish"]))


def test_prepare_dataset_filters():
    df = pd.DataFrame(
        {
            "text": [
                "Sales rose 10 % .",
                "sales  rose 10 % .",       # дубликат
                "Profit fell sharply .",
                "Profit fell sharply .",    # противоречивая метка
                "!!!",                      # пусто после очистки
                None,                       # пропуск
            ],
            "label": [2, 2, 0, 1, 1, 1],
        }
    )
    out = prepare_dataset(df, verbose=False)
    assert out["text_clean"].tolist() == ["sales rose num percent"]
    assert out["sentiment"].tolist() == ["positive"]
    assert list(out.columns) == ["text", "text_clean", "label", "sentiment"]
