"""EDA-функции для датасета с колонками text / label (Financial PhraseBank).

Используются в notebooks/01_eda.ipynb, можно вызывать и на других CSV
с такими же колонками.
"""
from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_LABEL_NAMES: Dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}

PathLike = Union[str, Path]


def _finish_plot(save_path: Optional[PathLike]) -> None:
    """Сохраняет текущую фигуру (если передан путь) и показывает её."""
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"График сохранён: {save_path}")
    plt.show()


def add_sentiment_names(
    df: pd.DataFrame,
    label_col: str = "label",
    label_names: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """Добавляет колонку sentiment с названием класса."""
    df = df.copy()
    df["sentiment"] = df[label_col].map(label_names or DEFAULT_LABEL_NAMES)
    return df


def dataset_overview(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> dict:
    """Размер, типы, пропуски, пустые строки, дубликаты. Печатает и возвращает словарь."""
    texts = df[text_col].astype(str)
    norm = texts.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

    info = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "empty_texts": int((texts.str.strip() == "").sum()),
        "duplicate_rows": int(df.duplicated(subset=[text_col, label_col]).sum()),
        "duplicate_texts": int(norm.duplicated().sum()),
        "conflicting_labels": int((df.groupby(norm)[label_col].nunique() > 1).sum()),
    }
    for key, value in info.items():
        print(f"{key:>20}: {value}")
    return info


def class_distribution(
    df: pd.DataFrame,
    class_col: str = "sentiment",
    plot: bool = True,
    save_path: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Количество и доля каждого класса; опционально столбчатая диаграмма (и её сохранение в png)."""
    counts = df[class_col].value_counts()
    order = [c for c in DEFAULT_LABEL_NAMES.values() if c in counts.index] or list(counts.index)
    counts = counts.reindex(order)
    table = pd.DataFrame({"count": counts, "share_%": (counts / len(df) * 100).round(1)})

    if plot:
        ax = counts.plot(kind="bar", figsize=(7, 4), rot=0)
        ax.set_title("Распределение классов")
        ax.set_xlabel("Класс")
        ax.set_ylabel("Количество текстов")
        _finish_plot(save_path)
    return table


def add_length_columns(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Добавляет char_len и word_len."""
    df = df.copy()
    df["char_len"] = df[text_col].astype(str).str.len()
    df["word_len"] = df[text_col].astype(str).str.split().str.len()
    return df


def text_length_stats(df: pd.DataFrame, class_col: str = "sentiment") -> pd.DataFrame:
    """Статистика длины в словах по классам и в целом (нужны колонки из add_length_columns)."""
    by_class = df.groupby(class_col)["word_len"].describe()
    by_class.loc["ALL"] = df["word_len"].describe()
    return by_class.round(1)


def plot_text_length_distribution(
    df: pd.DataFrame,
    class_col: str = "sentiment",
    bins: int = 40,
    save_path: Optional[PathLike] = None,
) -> None:
    """Гистограмма длины в словах + boxplot по классам."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    df["word_len"].hist(bins=bins, ax=axes[0])
    axes[0].set_title("Длина текста в словах")
    axes[0].set_xlabel("Слов")
    axes[0].set_ylabel("Количество")

    df.boxplot(column="word_len", by=class_col, ax=axes[1])
    axes[1].set_title("Длина в словах по классам")
    axes[1].set_xlabel("")
    fig.suptitle("")
    _finish_plot(save_path)


def show_extremes(df: pd.DataFrame, text_col: str = "text", n: int = 3) -> None:
    """Печатает самые короткие и самые длинные тексты."""
    print("Самые короткие:")
    for t in df.nsmallest(n, "word_len")[text_col]:
        print(" -", t)
    print("\nСамые длинные:")
    for t in df.nlargest(n, "word_len")[text_col]:
        print(" -", t)


def show_examples(
    df: pd.DataFrame,
    text_col: str = "text",
    class_col: str = "sentiment",
    n: int = 3,
    random_state: int = 42,
) -> None:
    """Печатает n случайных примеров из каждого класса."""
    for name, group in df.groupby(class_col):
        print(f"=== {name} ===")
        for t in group[text_col].sample(min(n, len(group)), random_state=random_state):
            print(" -", t)
        print()
