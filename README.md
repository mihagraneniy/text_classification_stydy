# Тональность финансовых новостей — classification mini-product

[![tests](https://github.com/mihagraneniy/text_classification_stydy/actions/workflows/tests.yml/badge.svg)](https://github.com/mihagraneniy/text_classification_stydy/actions/workflows/tests.yml)

Классификация коротких финансовых текстов на **negative / neutral / positive**: полный цикл
данные → preprocessing → baseline → улучшения → error analysis → inference.

Учебный проект (7 дней). Задание курса — в [docs/assignment/](docs/assignment/).

## Результат коротко

| Модель | Macro F1 (test) | Accuracy (test) | Macro F1 (CV на train) |
|---|---|---|---|
| Dummy (всегда «neutral») | 0.253 | 0.613 | — |
| **Baseline**: TF-IDF (1,2) + LogisticRegression | 0.804 | 0.867 | 0.743 ± 0.023 |
| **Лучшая**: TF-IDF слова (1,2) + символы (2–5) + LogReg (balanced, C=30) | **0.883** (+9.7%) | **0.916** | **0.862** ± 0.014 |

На более шумной разметке (`66agree`, предложения, где разметчики не были единогласны) macro F1 лучшей модели — **0.53–0.61**: см. [ограничения](#ограничения).

```text
> python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %" --text "The company is based in Espoo"
[negative] 1.00  Net sales fell by 10 %
[neutral ] 0.99  The company is based in Espoo
```

## Задача и данные

- **Задача:** по предложению из финансовой новости/пресс-релиза определить тональность для инвестора — negative, neutral или positive.
- **Датасет:** [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014) — предложения из новостей о финских компаниях на английском, размечены 16 экспертами.
  Используется конфигурация `sentences_allagree` — только предложения, где **все** разметчики согласны: 2264 предложения.
  Ревизия на Hugging Face зафиксирована в `load_data.py`, данные скачиваются автоматически.
- **Классы:** neutral 61% / positive 25% / negative 13% — дисбаланс, поэтому основная метрика — **macro F1**, split стратифицированный.
- **Split:** train 1806 / test 452 (80/20, `random_state=42`) — один и тот же для всех моделей. Варианты сравниваются по 5-fold CV на train, test — только для итоговой оценки.

## Структура проекта

```
├── src/finnews_sentiment/
│   ├── config.py                 # пути, random_state, параметры split
│   ├── pipeline.py               # весь цикл одной командой
│   ├── data/load_data.py         # загрузка PhraseBank (allagree — parquet, 75/66/50agree — архив авторов)
│   ├── features/preprocess.py    # clean_text, метки, prepare_dataset
│   ├── visualization/eda.py      # EDA: обзор, классы, длины, примеры
│   └── models/
│       ├── evaluate.py           # split, метрики, CV, сохранение результатов
│       ├── train_baseline.py     # dummy + baseline, save_model / load_model
│       ├── train_improved.py     # 8 экспериментов, сравнение, выбор лучшей модели
│       ├── error_analysis.py     # ошибки, confusion matrix, категории, интерпретация, 66agree
│       └── predict.py            # inference для новых текстов (Python API + CLI)
├── notebooks/                    # по ноутбуку на день: 01_eda … 07_demo
├── models/best_model.joblib      # лучшая модель (pipeline: vectorizer + классификатор)
├── reports/
│   ├── figures/                  # графики EDA, сравнения, confusion matrix, уверенности
│   ├── metrics/                  # baseline.json, best_model.json, comparison.md, noisy_66agree.json
│   ├── predictions/              # предсказания и ошибки на test, предсказания для новых текстов
│   └── error_analysis.md         # отчёт по ошибкам
├── examples/new_texts.csv        # demo: новые тексты, которых нет в датасете
├── tests/                        # pytest (настройки pytest и coverage — pyproject.toml)
├── .github/workflows/tests.yml   # CI: pytest + покрытие
├── configs/train_baseline.json
└── docs/assignment/              # задание курса
```

## Установка

Python 3.10+ (проверено на 3.13).

```powershell
git clone https://github.com/mihagraneniy/text_classification_stydy.git
cd text_classification_stydy
pip install -r requirements.txt
pytest
```

Тесты с покрытием (как в CI):

```powershell
pytest --cov --cov-report=term-missing --cov-report=html   # HTML-отчёт — htmlcov/index.html
```

**CI:** GitHub Actions (`.github/workflows/tests.yml`) на каждый push в `main` и pull request гоняет `pytest` на Python 3.11 и 3.13 с покрытием. Итог (тесты, упавшие тесты, таблица покрытия по модулям) — в Summary запуска; `junit.xml`, `coverage.xml` и HTML-отчёт — в артефактах `test-reports-py*`.

Модули лежат в `src/`, поэтому для запуска из консоли нужна переменная `PYTHONPATH`:

```powershell
$env:PYTHONPATH="src"          # Windows PowerShell
```
```bash
export PYTHONPATH=src          # Linux / macOS
```

Ноутбуки сами добавляют `../src` в путь; запускать их из папки `notebooks/`. После `git pull` перезапускайте ядро Jupyter — иначе останется старая версия модулей.

## Обучение

Весь цикл одной командой (из корня репо, ~6–7 минут; дольше всего — подбор C):

```powershell
python -m finnews_sentiment.pipeline
```

| Команда | Что делает |
|---|---|
| `python -m finnews_sentiment.pipeline` | данные → EDA-графики → preprocessing → baseline → 8 экспериментов → error analysis → demo |
| `python -m finnews_sentiment.pipeline --steps errors demo` | без переобучения: анализ ошибок и demo на сохранённой модели (~10 с) |
| `python -m finnews_sentiment.pipeline --steps data prep baseline` | только данные и baseline (~15 с) |
| `python -m finnews_sentiment.pipeline --no-noisy` | без проверки на 66agree (без скачивания архива) |

Отдельные шаги:

```powershell
python -m finnews_sentiment.data.load_data --output data/raw/phrasebank_allagree.csv
python -m finnews_sentiment.features.preprocess              # -> data/processed/phrasebank_clean.csv
python -m finnews_sentiment.models.train_baseline            # -> models/baseline.joblib, reports/metrics/baseline.json
python -m finnews_sentiment.models.train_improved            # -> models/best_model.joblib, reports/metrics/comparison.md
python -m finnews_sentiment.models.error_analysis            # -> reports/error_analysis.md, reports/figures/confusion_matrix.png
```

## Inference

Модель — один файл `models/best_model.joblib`: sklearn `Pipeline`, внутри которого vectorizer'ы с `preprocessor=clean_text` и классификатор.
На вход подаётся **сырой** текст: очистка применяется внутри модели так же, как при обучении. Переобучать ничего не нужно.

**Python:**

```python
from finnews_sentiment.models.predict import predict, predict_df

predict("Net sales fell by 12 % to EUR 30.1 mn .")          # строка или список строк
```

```json
[{"text": "Net sales fell by 12 % to EUR 30.1 mn .", "label": "negative", "label_id": 0, "confidence": 0.9989,
  "probs": {"negative": 0.9989, "neutral": 0.0, "positive": 0.001}, "uncertain": false}]
```

**Консоль:**

```powershell
python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %"
python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %" --json
python -m finnews_sentiment.models.predict --input examples/new_texts.csv --output reports/predictions/new_texts_pred.csv
```

| | Формат |
|---|---|
| **Вход** | строка или список строк (английский текст, одно предложение/заголовок); для файла — CSV с колонкой `text` (другая — `--text-col`) |
| **Выход** | `{text, label, label_id, confidence, probs, uncertain}`; для CSV — исходные колонки + `pred_label`, `confidence`, `uncertain`, `proba_negative/neutral/positive` |
| **label** | `negative` / `neutral` / `positive` (`label_id` 0 / 1 / 2); `None` — если после очистки от текста ничего не осталось |
| **uncertain** | `True`, если `confidence < 0.7` (`--threshold`): при уверенности ≥ 0.7 accuracy на test 97%, такие ответы лучше проверять вручную |

## Как получена лучшая модель

**Preprocessing** (`clean_text`): нижний регистр, NFKC, без HTML/ссылок, склейка токенизации PhraseBank (`5 %` → `5%`, `does n't` → `doesn't`), числа → `num`, `%` → `percent`, без пунктуации. Стоп-слова **не удаляются**: *up, down, not, against* несут тональность. `prepare_dataset` удаляет пропуски, слишком короткие тексты, противоречивые метки и дубликаты (2264 → 2258).

**Улучшения** (день 4, [reports/metrics/comparison.md](reports/metrics/comparison.md)) — каждое меняет одну вещь, сравнение по CV на train:

| Эксперимент | Что меняем | CV macro F1 | Test macro F1 | Вывод |
|---|---|---|---|---|
| baseline | TF-IDF(1,2) + LogReg | 0.743 | 0.804 | точка отсчёта |
| lr_balanced | `class_weight="balanced"` | 0.803 | 0.859 | ✅ recall negative 0.59 → 0.84 |
| keep_numbers | числа не заменяем на `num` | 0.803 | 0.872 | ❌ на CV ровно 0 |
| ngram_13_sublinear | (1,3)-граммы, sublinear tf, min_df=2 | 0.800 | 0.885 | ❌ на CV чуть хуже (на test выше — шум) |
| word_char_lr | + символьные n-gram char_wb(2,5) | 0.840 | 0.881 | ✅ устойчивы к словоформам |
| **word_char_lr_tuned** | + подбор C (вложенная CV) → C=30 | **0.862** | **0.883** | ✅ **лучшая по CV** |
| word_char_svc | LinearSVC вместо LogReg | 0.861 | 0.902 | ≈ ничья на CV |
| complement_nb | ComplementNB | 0.688 | 0.750 | ❌ хуже baseline |

Помогли три шага: веса классов (модель перестала тянуть всё к частому neutral), символьные n-gram и ослабление регуляризации (C=1 → 30).
Лучшая выбрана по CV, а не по test: LinearSVC на test выше, но на CV — ничья (0.861 против 0.862 при std ≈ 0.01).

![Сравнение улучшений](reports/figures/improvements_comparison.png)

## Error analysis

Подробно — [reports/error_analysis.md](reports/error_analysis.md) и `notebooks/05_error_analysis.ipynb`.

![Confusion matrix](reports/figures/confusion_matrix.png)

- **38 ошибок из 452** (у baseline — 60). negative → positive: 19 → 10, positive → neutral: 28 → 11. Цена весов классов — больше ложной тональности в нейтральных текстах (neutral → negative/positive: 5 → 12).
- **Падение в сравнении с прошлым периодом → positive** (*«sales slid to EUR86.4 m from EUR91.2 m»*, *«net loss widened to … from …»*): мешок слов видит «финансовые» слова, но не понимает, какое число больше.
- **Издержки и убытки переворачивают смысл:** *«Unit costs fell by 6.4 %»* — хорошо, а модель видит *fell* → negative. В таких текстах ошибок в 2.7 раза больше среднего.
- **Неявный позитив → neutral:** *«record high»*, *«signed a long-term supply deal»* — без явных слов роста.
- **Отрицания — не проблема** (ошибок меньше среднего); числа сами по себе тоже — проблема в их сравнении.
- **Уверенность полезна:** на ошибках средняя уверенность 0.63, на верных — 0.94; при пороге 0.9 модель отвечает на 76% текстов с accuracy 99%.

## Demo

`examples/new_texts.csv` — 11 новых предложений (написаны вручную, в датасете их нет) с ожидаемой меткой:

```powershell
python -m finnews_sentiment.pipeline --steps demo
```

Результат: **8 из 11**. Три ошибки — ровно failure cases из error analysis:

| Текст | Ожидали | Модель |
|---|---|---|
| The group plans to cut 300 jobs and close its plant in Tampere . | negative | neutral (0.98) |
| Unit costs fell by 8 % thanks to the new production line . | positive | negative (0.98) |
| Net loss widened to EUR 3.5 mn from EUR 1.2 mn a year earlier . | negative | positive (0.79) |

Полный demo-ноутбук — `notebooks/07_demo.ipynb`, inference — `notebooks/06_inference.ipynb`.

## Ограничения

1. **Только однозначные формулировки.** Модель обучена на `allagree`. На предложениях, где разметчики спорили (`66agree`), macro F1 падает до **0.53** (на всём, что модель не видела в 66agree, — 0.61): positive и negative уходят в neutral (recall 0.36 и 0.26). Для реального потока новостей стоит ожидать скорее ~0.6, чем 0.88.
2. **Мешок слов не понимает смысл сравнений:** *«from X to Y»*, *«loss widened»*, *«costs fell»* — систематические ошибки, причём **уверенные** (0.8–0.98), поэтому флаг `uncertain` их не ловит.
3. **Узкий словарь.** 1806 обучающих предложений из новостей о финских компаниях; лексики увольнений и закрытий почти нет — *«cut 300 jobs»* уверенно классифицируется как neutral. Возможны случайные корреляции (*«Microsoft … issued a patch»* → negative).
4. **Только английский и только короткие тексты** (одно предложение / заголовок). Длинную статью нужно резать на предложения; тональность не привязана к конкретной компании (нет aspect-based анализа).
5. **Оценка на маленьком test** (452 текста, 61 negative): разница в 1–2 п. macro F1 между моделями — в пределах шума; поэтому выбор — по CV.
6. **Модель — pickle scikit-learn.** Загружать той же версией sklearn, что при обучении; при другой версии — переобучить (`python -m finnews_sentiment.pipeline`).

**Что улучшать дальше:** признаки направления (разбор «from X to Y», сравнение чисел, «издержки + падение»), финансовый словарь тональности (Loughran–McDonald), обучение на 66agree/75agree, контекстные модели (FinBERT).

## Что сдано (по заданию)

| Требование | Где |
|---|---|
| Код (ноутбуки и скрипты) | `notebooks/01…07`, `src/finnews_sentiment/` |
| Графики EDA | `reports/figures/class_distribution.png`, `text_length_distribution.png` |
| Таблица сравнения методов | `reports/metrics/comparison.md` (+ `comparison.csv`, `improvements_comparison.png`) |
| Confusion matrix | `reports/figures/confusion_matrix.png` |
| Анализ ошибок | `reports/error_analysis.md`, `reports/predictions/best_model_errors.csv` |
| Лучшая модель | `models/best_model.joblib` |
| Inference на новых текстах | `src/finnews_sentiment/models/predict.py`, `examples/new_texts.csv` |
