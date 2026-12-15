"""Загрузка датасета Financial PhraseBank.

Пример запуска (из корня репо):
    python -m finnews_sentiment.data.load_data --output data/raw/phrasebank_allagree.csv
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

HF_REPO_ID = "takala/financial_phrasebank"
HF_REVISION = "c8f1e786b9213a3b842f7586615da0efb287b2ea"
CONFIGS = ("sentences_allagree", "sentences_75agree", "sentences_66agree", "sentences_50agree")

# В этой ревизии репозитория parquet есть только для allagree.
# Остальные конфигурации берём из оригинального архива авторов (он лежит в том же репозитории).
ZIP_FILENAME = "data/FinancialPhraseBank-v1.0.zip"
ZIP_MEMBERS = {
    "sentences_allagree": "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
    "sentences_75agree": "FinancialPhraseBank-v1.0/Sentences_75Agree.txt",
    "sentences_66agree": "FinancialPhraseBank-v1.0/Sentences_66Agree.txt",
    "sentences_50agree": "FinancialPhraseBank-v1.0/Sentences_50Agree.txt",
}
_LABELS = {"negative": 0, "neutral": 1, "positive": 2}


def _download(filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename, repo_type="dataset", revision=HF_REVISION)


def parse_phrasebank_txt(raw: str) -> pd.DataFrame:
    """Разбирает файл авторов: одна строка = 'предложение@метка'."""
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        text, label = line.rsplit("@", 1)
        rows.append((text.strip(), _LABELS[label.strip()]))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_phrasebank(config: str = "sentences_allagree") -> pd.DataFrame:
    """Скачивает PhraseBank с Hugging Face и возвращает DataFrame с колонками text, label.

    label: 0 = negative, 1 = neutral, 2 = positive.
    allagree — из parquet (как на днях 1–4), остальные конфигурации — из zip-архива авторов.
    """
    if config not in CONFIGS:
        raise ValueError(f"Неизвестная конфигурация {config!r}, доступны: {CONFIGS}")

    if config == "sentences_allagree":
        df = pd.read_parquet(_download(f"{config}/train-00000-of-00001.parquet")).rename(columns={"sentence": "text"})
        return df[["text", "label"]]

    with zipfile.ZipFile(_download(ZIP_FILENAME)) as zf:
        raw = zf.read(ZIP_MEMBERS[config]).decode("iso-8859-1")  # кодировка файлов авторов
    return parse_phrasebank_txt(raw)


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
