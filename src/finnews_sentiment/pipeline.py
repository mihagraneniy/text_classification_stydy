"""Весь цикл проекта одной командой: данные → preprocessing → baseline → улучшения → error analysis → demo.

Запуск из корня репо (PowerShell):
    $env:PYTHONPATH="src"
    python -m finnews_sentiment.pipeline                    # всё с нуля (~6–7 минут, дольше всего подбор C)
    python -m finnews_sentiment.pipeline --steps errors demo  # без переобучения: анализ и demo на сохранённой модели

Шаги:
    data      скачать PhraseBank (allagree) -> data/raw, графики EDA -> reports/figures
    prep      preprocessing -> data/processed/phrasebank_clean.csv
    baseline  dummy + TF-IDF/LogReg -> reports/metrics/baseline.json, models/baseline.joblib
    improved  эксперименты дня 4 -> reports/metrics/comparison.md, models/best_model.joblib
    errors    error analysis лучшей модели (+ проверка на 66agree) -> reports/error_analysis.md
    demo      предсказания для examples/new_texts.csv -> reports/predictions/new_texts_pred.csv
"""
import argparse
import time
import warnings
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # графики только сохраняем в файлы, окон не открываем
warnings.filterwarnings("ignore", message=".*non-interactive.*")

import matplotlib.pyplot as plt  # noqa: E402

from finnews_sentiment import config  # noqa: E402

STEPS = ["data", "prep", "baseline", "improved", "errors", "demo"]
DEMO_CSV = config.ROOT / "examples" / "new_texts.csv"


def step_data() -> None:
    from finnews_sentiment.data.load_data import load_phrasebank, save_csv
    from finnews_sentiment.visualization import eda

    raw = load_phrasebank(config.DATASET_CONFIG)
    save_csv(raw, config.RAW_CSV)
    print(f"Сырые данные: {config.RAW_CSV} ({len(raw)} строк)")

    df = eda.add_length_columns(eda.add_sentiment_names(raw))
    print(eda.class_distribution(df, save_path=config.FIGURES_DIR / "class_distribution.png"))
    eda.plot_text_length_distribution(df, save_path=config.FIGURES_DIR / "text_length_distribution.png")


def step_prep() -> None:
    import pandas as pd

    from finnews_sentiment.data.load_data import save_csv
    from finnews_sentiment.features.preprocess import prepare_dataset

    if not config.RAW_CSV.exists():
        step_data()
    clean = prepare_dataset(pd.read_csv(config.RAW_CSV))
    save_csv(clean, config.PROCESSED_CSV)
    print(f"Очищенные данные: {config.PROCESSED_CSV} ({len(clean)} строк)")


def step_baseline() -> None:
    from finnews_sentiment.models.evaluate import load_processed
    from finnews_sentiment.models.train_baseline import train_baseline

    train_baseline(load_processed(config.PROCESSED_CSV))


def step_improved(only: Optional[List[str]] = None) -> None:
    from finnews_sentiment.models.evaluate import load_processed
    from finnews_sentiment.models.train_improved import (
        plot_comparison, run_experiments, save_best, save_comparison, select_best,
    )

    df = load_processed(config.PROCESSED_CSV)
    table, fitted = run_experiments(df, only=only)
    if only:  # неполный прогон не должен затирать полную таблицу сравнения
        print(table[["cv_macro_f1", "cv_std", "test_macro_f1"]].to_string())
    else:
        save_comparison(table)
        plot_comparison(table, save_path=config.FIGURES_DIR / "improvements_comparison.png")
    best = select_best(table)
    print(f"Лучший по CV: {best}")
    save_best(best, table, fitted, df)


def step_errors(noisy: bool = True) -> None:
    from finnews_sentiment.models.error_analysis import run_error_analysis

    res = run_error_analysis(noisy=noisy, show=False)
    print(res["pairs"].to_string())
    if res["noisy"] is not None:
        print(res["noisy"].drop(columns=["confusion_matrix"]).to_string())


def step_demo() -> None:
    import pandas as pd

    from finnews_sentiment.models.predict import predict_file

    out = predict_file(DEMO_CSV, config.PREDICTIONS_DIR / "new_texts_pred.csv")
    cols = [c for c in ["text", "expected", "pred_label", "confidence", "uncertain"] if c in out.columns]
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(out[cols].to_string(index=False))
    if "expected" in out.columns:
        print(f"Совпало с ожиданием: {(out['pred_label'] == out['expected']).sum()} из {out['expected'].notna().sum()}")


def run(steps: List[str], noisy: bool = True) -> None:
    for name in STEPS:
        if name not in steps:
            continue
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        t0 = time.time()
        if name == "data":
            step_data()
        elif name == "prep":
            step_prep()
        elif name == "baseline":
            step_baseline()
        elif name == "improved":
            step_improved()
        elif name == "errors":
            step_errors(noisy=noisy)
        elif name == "demo":
            step_demo()
        plt.close("all")
        print(f"[{name}: {time.time() - t0:.1f} c]")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Полный цикл: данные → модель → анализ ошибок → предсказания.")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS, help="Какие шаги запустить (по умолчанию все).")
    parser.add_argument("--no-noisy", action="store_true", help="Не проверять на sentences_66agree (без скачивания архива).")
    args = parser.parse_args(argv)
    run(args.steps, noisy=not args.no_noisy)


if __name__ == "__main__":
    main()
