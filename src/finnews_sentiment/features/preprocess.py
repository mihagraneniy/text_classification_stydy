"""Предобработка текстов и меток для классификации тональности.

Один и тот же `clean_text` используется и при обучении, и на inference,
поэтому все правила очистки живут только здесь.

Пример запуска (из корня репо, с src в PYTHONPATH):
    python -m finnews_sentiment.features.preprocess \
        --input data/raw/phrasebank_allagree.csv \
        --output data/processed/phrasebank_clean.csv
"""
import argparse
import re
import unicodedata
from pathlib import Path
from typing import Dict

import pandas as pd

# ---------------------------------------------------------------- метки

LABEL2ID: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}


def encode_labels(labels: pd.Series) -> pd.Series:
    """Приводит метки к int 0/1/2.

    Принимает как числа (0/1/2), так и строки ("Positive", " neutral ", ...).
    Падает с понятной ошибкой, если встретилась неизвестная метка.
    """
    if pd.api.types.is_numeric_dtype(labels):
        encoded = labels.astype(int)
    else:
        encoded = labels.astype(str).str.strip().str.lower().map(LABEL2ID)

    unknown = labels[encoded.isna() | ~encoded.isin(list(ID2LABEL))]
    if len(unknown):
        raise ValueError(f"Неизвестные метки: {sorted(unknown.astype(str).unique())[:10]}")
    return encoded.astype(int)


def decode_labels(ids) -> list:
    """0/1/2 -> negative/neutral/positive."""
    return [ID2LABEL[int(i)] for i in ids]


# ---------------------------------------------------------------- текст

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
# В PhraseBank токены разделены пробелами: "rose 5 % ." , "does n't"
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%)\]])")
_SPACE_BEFORE_NT_RE = re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_NON_WORD_RE = re.compile(r"[^\w\s']")
_STRAY_APOSTROPHE_RE = re.compile(r"(?<!\w)'|'(?!\w)")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text, replace_numbers: bool = True) -> str:
    """Очищает и нормализует один текст.

    Шаги:
    1. Unicode NFKC (разные виды пробелов/кавычек -> обычные), нижний регистр
    2. Удаление HTML-тегов и ссылок
    3. Склейка "рваной" токенизации PhraseBank: "5 %" -> "5%", "does n't" -> "doesn't"
    4. Числа -> токен "num", "%" -> "percent" (TF-IDF по умолчанию теряет и то, и другое)
    5. Удаление пунктуации (апострофы внутри слов сохраняются), схлопывание пробелов

    Стоп-слова НЕ удаляются: up/down/not/no/against несут тональность.
    """
    if not isinstance(text, str):
        return ""

    txt = unicodedata.normalize("NFKC", text).lower()
    txt = _HTML_RE.sub(" ", txt)
    txt = _URL_RE.sub(" ", txt)

    txt = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", txt)
    txt = _SPACE_BEFORE_NT_RE.sub(r"\1", txt)

    if replace_numbers:
        txt = _NUMBER_RE.sub(" num ", txt)
    txt = txt.replace("%", " percent ")

    txt = _NON_WORD_RE.sub(" ", txt)
    txt = txt.replace("_", " ")
    txt = _STRAY_APOSTROPHE_RE.sub(" ", txt)
    return _SPACES_RE.sub(" ", txt).strip()


def _dedup_key(texts: pd.Series) -> pd.Series:
    """Ключ для поиска дубликатов: исходный текст без регистра и лишних пробелов.

    Берём не text_clean, а исходник: после замены чисел на "num" разные
    предложения ("profit rose to 5 mn from 3 mn" / "... to 3 mn from 5 mn")
    совпали бы, хотя метки у них законно разные.
    """
    return texts.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def prepare_dataset(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    min_words: int = 2,
    replace_numbers: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Полный preprocessing step для обучения.

    Возвращает DataFrame с колонками: text, text_clean, label (0/1/2), sentiment (строкой).
    Удаляет: пропуски, пустые/слишком короткие тексты после очистки,
    тексты с противоречивыми метками, дубликаты.
    """
    report = {"исходно": len(df)}

    out = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    out = out.dropna(subset=["text", "label"])
    report["после удаления пропусков"] = len(out)

    out["label"] = encode_labels(out["label"])
    out["sentiment"] = decode_labels(out["label"])
    out["text_clean"] = out["text"].map(lambda t: clean_text(t, replace_numbers=replace_numbers))

    n_words = out["text_clean"].str.split().str.len()
    out = out[n_words >= min_words]
    report[f"после удаления пустых/коротких (< {min_words} слов)"] = len(out)

    key = _dedup_key(out["text"])
    conflicting = out.groupby(key)["label"].transform("nunique") > 1
    out = out[~conflicting]
    report["после удаления противоречивых меток"] = len(out)

    out = out[~_dedup_key(out["text"]).duplicated()]
    report["после удаления дубликатов"] = len(out)

    if verbose:
        for step, n in report.items():
            print(f"{step:>45}: {n}")

    return out[["text", "text_clean", "label", "sentiment"]].reset_index(drop=True)


# -------------------------------------------- совместимость с train/predict

def clean_news_data(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Добавляет колонку text_clean (используется на inference: строки не удаляются)."""
    df = df.copy()
    df["text_clean"] = df[text_col].map(clean_text)
    return df


def add_basic_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Простые числовые признаки по исходному тексту (для анализа, в модели пока не используются)."""
    df = df.copy()
    raw = df[text_col].astype(str)
    df["text_len_words"] = raw.str.split().str.len()
    df["number_count"] = raw.str.count(_NUMBER_RE.pattern)
    df["has_percent"] = raw.str.contains("%", regex=False).astype(int)
    return df


def main(input_path: str, output_path: str, min_words: int) -> None:
    df = pd.read_csv(input_path)
    clean = prepare_dataset(df, min_words=min_words)
    output_p = Path(output_path)
    output_p.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_p, index=False)
    print(f"Сохранён очищенный датасет: {output_p} (shape={clean.shape})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Очистка текстов и подготовка меток.")
    parser.add_argument("--input", type=str, default="data/raw/phrasebank_allagree.csv")
    parser.add_argument("--output", type=str, default="data/processed/phrasebank_clean.csv")
    parser.add_argument("--min-words", type=int, default=2)
    args = parser.parse_args()

    main(args.input, args.output, args.min_words)
