"""Загрузка датасета Financial PhraseBank.

Пример запуска (из корня репо):
    python -m finnews_sentiment.data.load_data --output data/raw/phrasebank_allagree.csv
"""
import argparse
from pathlib import Path

import pandas as pd

HF_REPO_ID = "takala/financial_phrasebank"
HF_REVISION = "c8f1e786b9213a3b842f7586615da0efb287b2ea"
CONFIGS = ("sentences_allagree", "sentences_75agree", "sentences_66agree", "sentences_50agree")


def load_phrasebank(config: str = "sentences_allagree") -> pd.DataFrame:
    """Скачивает PhraseBank с Hugging Face и возвращает DataFrame с колонками text, label.

    label: 0 = negative, 1 = neutral, 2 = positive.
    """
    if config not in CONFIGS:
        raise ValueError(f"Неизвестная конфигурация {config!r}, доступны: {CONFIGS}")

    from huggingface_hub import hf_hub_download

    file_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"{config}/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=HF_REVISION,
    )
    df = pd.read_parquet(file_path).rename(columns={"sentence": "text"})
    return df[["text", "label"]]


def load_csv(path: Path) -> pd.DataFrame:
    """Загрузка CSV, сохранённого ранее (колонки text, label)."""
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main(output_path: str, config: str) -> None:
    df = load_phrasebank(config)
    output_p = Path(output_path)
    save_csv(df, output_p)
    print(f"Сохранён датасет: {output_p} (shape={df.shape})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Скачивание Financial PhraseBank в CSV.")
    parser.add_argument("--output", type=str, default="data/raw/phrasebank_allagree.csv")
    parser.add_argument("--config", type=str, default="sentences_allagree", choices=CONFIGS)
    args = parser.parse_args()

    main(args.output, args.config)
