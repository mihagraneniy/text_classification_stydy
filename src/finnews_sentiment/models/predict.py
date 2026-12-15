"""Inference: тональность новых финансовых текстов без переобучения (день 6).

Модель — один файл models/best_model.joblib: sklearn Pipeline, внутри которого
TF-IDF (слова + символы) с clean_text в качестве preprocessor и LogisticRegression.
Поэтому на вход подаётся СЫРОЙ текст — очистка применяется внутри модели ровно так же,
как при обучении.

Формат входа: строка или список строк (английский текст одного предложения/заголовка).
Формат выхода: для каждого текста словарь
    {
        "text": исходный текст,
        "label": "negative" | "neutral" | "positive" | None (пустой текст),
        "label_id": 0 | 1 | 2 | None,
        "confidence": вероятность выбранного класса (0..1),
        "probs": {"negative": p0, "neutral": p1, "positive": p2},
        "uncertain": True, если confidence < порога (по умолчанию 0.7) — такой ответ лучше проверить,
    }

Python:
    from finnews_sentiment.models.predict import predict
    predict(["Operating profit rose to EUR 5 mn from EUR 3 mn ."])

Консоль (из корня репо, PowerShell: сначала $env:PYTHONPATH="src"):
    python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %" --text "The company is based in Espoo"
    python -m finnews_sentiment.models.predict --input examples/new_texts.csv --output reports/predictions/new_texts_pred.csv
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import pandas as pd

from finnews_sentiment import config
from finnews_sentiment.features.preprocess import ID2LABEL, clean_text
from finnews_sentiment.models.train_baseline import load_model

BEST_MODEL_PATH = config.MODELS_DIR / "best_model.joblib"
UNCERTAIN_THRESHOLD = 0.7  # день 5: при уверенности ≥ 0.7 accuracy на test 97%, ниже — почти треть ответов ошибочна


@lru_cache(maxsize=4)
def _cached_model(path: str):
    return load_model(path)


def get_model(model_path: Union[str, Path] = BEST_MODEL_PATH):
    """Загружает модель один раз и дальше берёт из кэша. Возвращает (model, meta)."""
    path = Path(model_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Модель не найдена: {path}. Сначала обучите её (день 4: train_improved).")
    return _cached_model(str(path))


def _as_list(texts: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(texts, str):
        return [texts]
    texts = list(texts)
    for t in texts:
        if t is not None and not isinstance(t, str) and not (isinstance(t, float) and pd.isna(t)):
            raise TypeError(f"Ожидается текст (str), получено {type(t).__name__}: {t!r}")
    return ["" if t is None or (isinstance(t, float) and pd.isna(t)) else t for t in texts]


def predict(
    texts: Union[str, Iterable[str]],
    model=None,
    model_path: Union[str, Path] = BEST_MODEL_PATH,
    threshold: float = UNCERTAIN_THRESHOLD,
) -> List[Dict]:
    """Предсказывает тональность для одного текста или списка текстов.

    model — уже загруженная модель (если не передана, грузится из model_path).
    Тексты, от которых после очистки ничего не осталось, не классифицируются: label=None.
    """
    items = _as_list(texts)
    if model is None:
        model, _ = get_model(model_path)

    valid = [i for i, t in enumerate(items) if clean_text(t)]
    results: List[Dict] = [
        {"text": t, "label": None, "label_id": None, "confidence": None, "probs": None, "uncertain": True} for t in items
    ]
    if not valid:
        return results

    batch = [items[i] for i in valid]
    proba = model.predict_proba(batch)
    classes = [int(c) for c in model.classes_]
    for row, i in zip(proba, valid):
        k = int(row.argmax())
        conf = float(row[k])
        results[i].update({
            "label": ID2LABEL[classes[k]],
            "label_id": classes[k],
            "confidence": round(conf, 4),
            "probs": {ID2LABEL[c]: round(float(p), 4) for c, p in zip(classes, row)},
            "uncertain": conf < threshold,
        })
    return results


def predict_one(text: str, **kwargs) -> Dict:
    """Удобная обёртка для одного текста."""
    return predict([text], **kwargs)[0]


def results_frame(results: List[Dict]) -> pd.DataFrame:
    """Результаты predict -> аккуратная таблица для просмотра (вероятности по колонкам, «—» для пустых текстов)."""
    rows = []
    for r in results:
        row = {
            "text": r["text"],
            "label": r["label"] if r["label"] is not None else "—",
            "confidence": r["confidence"],
            "uncertain": r["uncertain"],
        }
        for name in ID2LABEL.values():
            row[f"p_{name}"] = r["probs"][name] if r["probs"] else None
        rows.append(row)
    return pd.DataFrame(rows)


def predict_df(df: pd.DataFrame, text_col: str = "text", **kwargs) -> pd.DataFrame:
    """Добавляет к таблице колонки pred_label, confidence, uncertain и proba_<класс>."""
    if text_col not in df.columns:
        raise KeyError(f"В таблице нет колонки {text_col!r}; есть: {list(df.columns)}")
    res = predict(df[text_col].tolist(), **kwargs)
    out = df.copy()
    out["pred_label"] = [r["label"] for r in res]
    out["confidence"] = [r["confidence"] for r in res]
    out["uncertain"] = [r["uncertain"] for r in res]
    for name in ID2LABEL.values():
        out[f"proba_{name}"] = [r["probs"][name] if r["probs"] else None for r in res]
    return out


def predict_file(input_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None, text_col: str = "text", **kwargs) -> pd.DataFrame:
    """CSV с колонкой text -> CSV с предсказаниями."""
    df = pd.read_csv(input_path)
    out = predict_df(df, text_col=text_col, **kwargs)
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)
        print(f"Предсказания сохранены: {output_path}")
    return out


def _print_results(results: List[Dict]) -> None:
    for r in results:
        if r["label"] is None:
            print(f"[   —    ]        {r['text']!r}  (пустой текст, не классифицирован)")
            continue
        flag = "  (!) неуверенно, проверить" if r["uncertain"] else ""
        print(f"[{r['label']:^8}] {r['confidence']:.2f}  {r['text']}{flag}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Тональность финансовых текстов (negative / neutral / positive).")
    parser.add_argument("--text", action="append", help="Текст для классификации (можно указать несколько раз).")
    parser.add_argument("--input", help="CSV с новыми текстами.")
    parser.add_argument("--text-col", default="text", help="Колонка с текстом во входном CSV (по умолчанию text).")
    parser.add_argument("--output", help="Куда сохранить CSV с предсказаниями (для --input).")
    parser.add_argument("--model", default=str(BEST_MODEL_PATH), help="Путь к модели (joblib).")
    parser.add_argument("--threshold", type=float, default=UNCERTAIN_THRESHOLD, help="Порог уверенности для пометки uncertain.")
    parser.add_argument("--json", action="store_true", help="Вывести результат в JSON.")
    args = parser.parse_args(argv)

    if not args.text and not args.input:
        parser.error("нужен --text или --input")

    kwargs = {"model_path": args.model, "threshold": args.threshold}
    if args.input:
        out = predict_file(args.input, args.output, text_col=args.text_col, **kwargs)
        if args.json:
            print(out.to_json(orient="records", force_ascii=False, indent=2))
        else:
            cols = [args.text_col, "pred_label", "confidence", "uncertain"]
            with pd.option_context("display.max_colwidth", 90, "display.width", 200):
                print(out[cols].to_string(index=False))
    if args.text:
        results = predict(args.text, **kwargs)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        else:
            _print_results(results)


if __name__ == "__main__":
    main()
