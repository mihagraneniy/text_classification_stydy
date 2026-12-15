import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment.data.load_data import load_phrasebank, parse_phrasebank_txt  # noqa: E402


def test_parse_phrasebank_txt():
    raw = "Sales rose 5 % .@positive\r\nE-mail: a@b.com is listed .@neutral\n\nLoss widened .@negative\n"
    df = parse_phrasebank_txt(raw)
    assert df["text"].tolist() == ["Sales rose 5 % .", "E-mail: a@b.com is listed .", "Loss widened ."]
    assert df["label"].tolist() == [2, 1, 0]


def test_unknown_config():
    with pytest.raises(ValueError):
        load_phrasebank("sentences_99agree")
