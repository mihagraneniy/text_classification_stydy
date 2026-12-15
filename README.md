<div align="center">

# 📈 FinNews Sentiment

**Тональность финансовых новостей: negative · neutral · positive**

Учебный classification mini-product — полный цикл от сырых данных до предсказаний на новых текстах

[![tests](https://github.com/mihagraneniy/text_classification_stydy/actions/workflows/tests.yml/badge.svg)](https://github.com/mihagraneniy/text_classification_stydy/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![Macro F1](https://img.shields.io/badge/macro%20F1%20(test)-0.883-2ea44f)
[![Dataset](https://img.shields.io/badge/data-Financial%20PhraseBank-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/takala/financial_phrasebank)

</div>

```text
$ python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %" --text "The company is based in Espoo"
[negative] 1.00  Net sales fell by 10 %
[neutral ] 0.99  The company is based in Espoo
```

## Содержание

- [Результат](#результат)
- [Быстрый старт](#быстрый-старт)
- [Задача и данные](#задача-и-данные)
- [Как устроен проект](#как-устроен-проект)
- [Обучение](#обучение)
- [Inference: предсказания для новых текстов](#inference-предсказания-для-новых-текстов)
- [Baseline и улучшения](#baseline-и-улучшения)
- [Error analysis](#error-analysis)
- [Demo](#demo)
- [Ограничения](#ограничения)
- [Тесты и CI](#тесты-и-ci)
- [Что сдано по заданию](#что-сдано-по-заданию)

## Результат

| Модель | Macro F1 (test) | Accuracy (test) | Macro F1 (5-fold CV) |
|---|:---:|:---:|:---:|
| Dummy — всегда «neutral» | 0.253 | 0.613 | — |
| Baseline — TF-IDF (1,2) + LogisticRegression | 0.804 | 0.867 | 0.743 ± 0.023 |
| **Лучшая — TF-IDF слова (1,2) + символы (2–5) + LogReg (balanced, C=30)** | **0.883** <sub>(+9.7%)</sub> | **0.916** | **0.862** ± 0.014 |

> [!NOTE]
> Это качество на **однозначных** формулировках (все разметчики согласны). На предложениях, где эксперты спорили, macro F1 — **0.53–0.61**, см. [ограничения](#ограничения).

## Быстрый старт

```powershell
git clone https://github.com/mihagraneniy/text_classification_stydy.git
cd text_classification_stydy
pip install -r requirements.txt

$env:PYTHONPATH="src"                       # Linux / macOS: export PYTHONPATH=src
python -m finnews_sentiment.models.predict --text "Operating profit rose to EUR 12.4 mn from EUR 8.1 mn ."
```

Обученная модель уже лежит в репозитории (`models/best_model.joblib`) — для предсказаний ничего обучать не нужно.
Требуется Python 3.11+ (CI проверяет 3.11 и 3.13).

## Задача и данные

**Задача:** по предложению из финансовой новости или пресс-релиза определить её тональность для инвестора — *negative*, *neutral* или *positive*.

**Датасет:** [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014) — предложения из англоязычных новостей о финских компаниях, размеченные 16 экспертами с финансовым образованием.

| | |
|---|---|
| Конфигурация | `sentences_allagree` — только предложения, где согласны **все** разметчики |
| Размер | 2264 предложения → 2258 после preprocessing (5 дубликатов, 1 слишком короткий текст) |
| Классы | neutral 61% · positive 25% · negative 13% — дисбаланс, поэтому основная метрика **macro F1** |
| Split | train 1806 / test 452, стратифицированный, `random_state=42` — один для всех моделей |
| Выбор модели | по 5-fold CV на train; test — только для итоговой оценки |
| Загрузка | автоматически с Hugging Face, ревизия зафиксирована в [`load_data.py`](src/finnews_sentiment/data/load_data.py) |

<p align="center">
  <img src="reports/figures/class_distribution.png" width="45%" alt="Распределение классов">
  <img src="reports/figures/text_length_distribution.png" width="50%" alt="Длины текстов">
</p>

## Как устроен проект

```mermaid
flowchart LR
    A[PhraseBank<br/>allagree] --> B[preprocess<br/>clean_text]
    B --> C[baseline<br/>TF-IDF + LogReg]
    C --> D[8 экспериментов<br/>выбор по CV]
    D --> E[(best_model.joblib)]
    E --> F[error analysis<br/>+ 66agree]
    E --> G[predict<br/>новые тексты]
```

Логика — в пакете `src/finnews_sentiment/`, ноутбуки только вызывают его функции и показывают результаты. По одному ноутбуку на день курса:

| День | Ноутбук | Модуль | Итог |
|:---:|---|---|---|
| 1 | [01_eda](notebooks/01_eda.ipynb) | `data/load_data.py`, `visualization/eda.py` | датасет, классы, длины, примеры |
| 2 | [02_preprocessing](notebooks/02_preprocessing.ipynb) | `features/preprocess.py` | `clean_text`, метки, `prepare_dataset` |
| 3 | [03_baseline](notebooks/03_baseline.ipynb) | `models/train_baseline.py`, `models/evaluate.py` | baseline: macro F1 0.804 |
| 4 | [04_improvements](notebooks/04_improvements.ipynb) | `models/train_improved.py` | 8 экспериментов, лучшая: 0.883 |
| 5 | [05_error_analysis](notebooks/05_error_analysis.ipynb) | `models/error_analysis.py` | confusion matrix, failure cases, 66agree |
| 6 | [06_inference](notebooks/06_inference.ipynb) | `models/predict.py` | Python API + CLI |
| 7 | [07_demo](notebooks/07_demo.ipynb) | `pipeline.py` | итоги, demo, запуск по инструкции |

<details>
<summary><b>Структура репозитория</b></summary>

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
├── notebooks/                    # 01_eda … 07_demo
├── models/best_model.joblib      # лучшая модель: pipeline (vectorizer'ы + классификатор)
├── reports/
│   ├── figures/                  # графики EDA, сравнения, confusion matrix, уверенности
│   ├── metrics/                  # baseline.json, best_model.json, comparison.md, noisy_66agree.json
│   ├── predictions/              # предсказания и ошибки на test, предсказания для новых текстов
│   └── error_analysis.md         # отчёт по ошибкам
├── examples/new_texts.csv        # demo: новые тексты, которых нет в датасете
├── tests/                        # pytest
├── configs/train_baseline.json
├── pyproject.toml                # настройки pytest и coverage
├── .github/workflows/tests.yml   # CI
└── docs/assignment/              # задание курса
```

</details>

## Обучение

Весь цикл — одной командой из корня репозитория (~6–7 минут, дольше всего подбор `C`):

```powershell
$env:PYTHONPATH="src"
python -m finnews_sentiment.pipeline
```

| Команда | Что делает | Время |
|---|---|:---:|
| `python -m finnews_sentiment.pipeline` | данные → EDA-графики → preprocessing → baseline → 8 экспериментов → error analysis → demo | ~7 мин |
| `... pipeline --steps errors demo` | анализ ошибок и demo на сохранённой модели, без переобучения | ~10 с |
| `... pipeline --steps data prep baseline` | только данные и baseline | ~15 с |
| `... pipeline --no-noisy` | без проверки на 66agree (не скачивает архив) | |

<details>
<summary><b>Отдельные шаги</b></summary>

```powershell
python -m finnews_sentiment.data.load_data --output data/raw/phrasebank_allagree.csv
python -m finnews_sentiment.features.preprocess        # -> data/processed/phrasebank_clean.csv
python -m finnews_sentiment.models.train_baseline      # -> models/baseline.joblib, reports/metrics/baseline.json
python -m finnews_sentiment.models.train_improved      # -> models/best_model.joblib, reports/metrics/comparison.md
python -m finnews_sentiment.models.error_analysis      # -> reports/error_analysis.md, reports/figures/confusion_matrix.png
```

</details>

> [!TIP]
> Ноутбуки сами добавляют `../src` в путь — запускайте их из папки `notebooks/`. После `git pull` перезапускайте ядро Jupyter, иначе останется старая версия модулей.

## Inference: предсказания для новых текстов

Модель — один файл `models/best_model.joblib`: sklearn `Pipeline`, в котором vectorizer'ы используют `preprocessor=clean_text`.
На вход подаётся **сырой** текст — очистка выполняется внутри модели так же, как при обучении.

**Python**

```python
from finnews_sentiment.models.predict import predict, predict_df

predict("Net sales fell by 12 % to EUR 30.1 mn .")   # строка или список строк
```

```json
[{"text": "Net sales fell by 12 % to EUR 30.1 mn .", "label": "negative", "label_id": 0, "confidence": 0.9989,
  "probs": {"negative": 0.9989, "neutral": 0.0, "positive": 0.001}, "uncertain": false}]
```

**Консоль**

```powershell
python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %"
python -m finnews_sentiment.models.predict --text "Net sales fell by 10 %" --json
python -m finnews_sentiment.models.predict --input examples/new_texts.csv --output reports/predictions/new_texts_pred.csv
```

| | Формат |
|---|---|
| **Вход** | строка или список строк — английский текст, одно предложение или заголовок; для файла — CSV с колонкой `text` (другая — `--text-col`) |
| **Выход** | `{text, label, label_id, confidence, probs, uncertain}`; для CSV — исходные колонки + `pred_label`, `confidence`, `uncertain`, `proba_*` |
| **label** | `negative` / `neutral` / `positive` (`label_id` 0 / 1 / 2); `None`, если после очистки от текста ничего не осталось |
| **uncertain** | `True`, если `confidence < 0.7` (`--threshold`). При уверенности ≥ 0.7 accuracy на test — 97%; остальные ответы лучше проверять вручную |

## Baseline и улучшения

**Preprocessing** (`clean_text`): нижний регистр, NFKC, без HTML и ссылок, склейка токенизации PhraseBank (`5 %` → `5%`, `does n't` → `doesn't`), числа → `num`, `%` → `percent`, без пунктуации.
Стоп-слова **не удаляются**: *up, down, not, against* несут тональность.

**Улучшения** — каждый эксперимент меняет одну вещь; сравнение по CV на train ([comparison.md](reports/metrics/comparison.md)):

| Эксперимент | Что меняем | CV macro F1 | Test macro F1 | |
|---|---|:---:|:---:|---|
| baseline | TF-IDF (1,2) + LogReg | 0.743 | 0.804 | точка отсчёта |
| lr_balanced | `class_weight="balanced"` | 0.803 | 0.859 | ✅ recall negative 0.59 → 0.84 |
| keep_numbers | числа не заменяются на `num` | 0.803 | 0.872 | ❌ на CV без изменений |
| ngram_13_sublinear | (1,3)-граммы, sublinear tf, min_df=2 | 0.800 | 0.885 | ❌ на CV чуть хуже; на test выше — шум |
| word_char_lr | + символьные n-gram char_wb (2,5) | 0.840 | 0.881 | ✅ устойчивы к словоформам |
| **word_char_lr_tuned** | + подбор C во вложенной CV → C=30 | **0.862** | **0.883** | ✅ **лучшая по CV** |
| word_char_svc | LinearSVC вместо LogReg | 0.861 | 0.902 | ≈ ничья на CV |
| complement_nb | ComplementNB | 0.688 | 0.750 | ❌ хуже baseline |

Помогли три шага: **веса классов** (модель перестала тянуть всё к частому neutral), **символьные n-gram** и **ослабление регуляризации** (C=1 → 30).
LinearSVC на test выше, но на CV — ничья (0.861 против 0.862 при std ≈ 0.01), а выбор делается по CV, чтобы не подгонять модель под test.

<p align="center"><img src="reports/figures/improvements_comparison.png" width="75%" alt="Сравнение улучшений"></p>

## Error analysis

Подробно — [reports/error_analysis.md](reports/error_analysis.md) и ноутбук [05_error_analysis](notebooks/05_error_analysis.ipynb).

<p align="center"><img src="reports/figures/confusion_matrix.png" width="85%" alt="Confusion matrix"></p>

- **38 ошибок из 452** (у baseline — 60): negative → positive 19 → 10, positive → neutral 28 → 11. Цена весов классов — больше ложной тональности в нейтральных текстах (neutral → negative/positive: 5 → 12).
- **Падение относительно прошлого периода → positive** — *«sales slid to EUR86.4 m from EUR91.2 m»*, *«net loss widened to … from …»*. Мешок слов видит «финансовые» слова, но не понимает, какое число больше.
- **Издержки и убытки переворачивают смысл** — *«Unit costs fell by 6.4 %»* это хорошо, но модель видит *fell* → negative. В таких текстах ошибок в 2.7 раза больше среднего.
- **Неявный позитив → neutral** — *«record high»*, *«signed a long-term supply deal»*: явных слов роста нет.
- **Отрицания и числа сами по себе — не проблема**: ошибок там не больше среднего; проблема в *сравнении* чисел.
- **Уверенность полезна**: средняя уверенность на ошибках 0.63, на верных ответах 0.94. При пороге 0.9 модель отвечает на 76% текстов с accuracy 99%.

## Demo

[`examples/new_texts.csv`](examples/new_texts.csv) — 11 предложений, написанных вручную (в датасете их нет), с ожидаемой меткой:

```powershell
python -m finnews_sentiment.pipeline --steps demo
```

Модель угадала **8 из 11**. Все три ошибки — ровно failure cases из error analysis:

| Текст | Ожидали | Модель |
|---|:---:|:---:|
| The group plans to cut 300 jobs and close its plant in Tampere . | negative | neutral (0.98) |
| Unit costs fell by 8 % thanks to the new production line . | positive | negative (0.98) |
| Net loss widened to EUR 3.5 mn from EUR 1.2 mn a year earlier . | negative | positive (0.79) |

Интерактивное demo со своими текстами — ноутбук [07_demo](notebooks/07_demo.ipynb).

## Ограничения

1. **Только однозначные формулировки.** Модель обучена на `allagree`. На предложениях, где эксперты спорили (`66agree`), macro F1 падает до **0.53** (на всём, что модель не видела в 66agree, — 0.61): positive и negative уходят в neutral (recall 0.36 и 0.26). Для реального потока новостей стоит ожидать скорее ~0.6, чем 0.88.
2. **Мешок слов не понимает сравнений** — *«from X to Y»*, *«loss widened»*, *«costs fell»* дают систематические и при этом **уверенные** ошибки (0.8–0.98), которые флаг `uncertain` не ловит.
3. **Узкий словарь.** 1806 обучающих предложений о финских компаниях; лексики увольнений и закрытий почти нет — *«cut 300 jobs»* уверенно получает neutral. Возможны случайные корреляции (*«Microsoft … issued a patch»* → negative).
4. **Только английский и только короткие тексты** (предложение или заголовок). Статью нужно делить на предложения; тональность не привязана к конкретной компании.
5. **Маленький test** (452 текста, 61 negative): разница в 1–2 п. macro F1 между моделями — в пределах шума, поэтому модель выбирается по CV.
6. **Модель — pickle scikit-learn.** Загружать лучше той же версией sklearn, что при обучении; при несовместимости — переобучить: `python -m finnews_sentiment.pipeline`.

**Что можно улучшить:** признаки направления (разбор «from X to Y», сравнение чисел, «издержки + падение»), финансовый словарь тональности (Loughran–McDonald), обучение на 66agree/75agree, контекстные модели (FinBERT).

## Тесты и CI

```powershell
pytest                                                     # все тесты
pytest --cov --cov-report=term-missing --cov-report=html   # с покрытием; HTML-отчёт — htmlcov/index.html
```

[GitHub Actions](.github/workflows/tests.yml) на каждый push в `main` и pull request запускает `pytest` с покрытием на Python 3.11 и 3.13:

- в **Summary** запуска — сколько тестов прошло и упало, список упавших тестов, таблица покрытия по модулям;
- в **артефактах** `test-reports-py*` — `junit.xml`, `coverage.xml` и HTML-отчёт покрытия.

Настройки pytest и coverage — в [`pyproject.toml`](pyproject.toml).

## Что сдано по заданию

| Требование | Где |
|---|---|
| Код: ноутбуки и скрипты | [`notebooks/`](notebooks/), [`src/finnews_sentiment/`](src/finnews_sentiment/) |
| Графики EDA | [`class_distribution.png`](reports/figures/class_distribution.png), [`text_length_distribution.png`](reports/figures/text_length_distribution.png) |
| Таблица сравнения методов | [`comparison.md`](reports/metrics/comparison.md), [`improvements_comparison.png`](reports/figures/improvements_comparison.png) |
| Confusion matrix | [`confusion_matrix.png`](reports/figures/confusion_matrix.png) |
| Анализ ошибок | [`error_analysis.md`](reports/error_analysis.md), [`best_model_errors.csv`](reports/predictions/best_model_errors.csv) |
| Лучшая модель | [`models/best_model.joblib`](models/best_model.joblib) |
| Inference на новых текстах | [`predict.py`](src/finnews_sentiment/models/predict.py), [`examples/new_texts.csv`](examples/new_texts.csv) |

---

<sub>Учебный проект курса по text classification — задание в [docs/assignment/](docs/assignment/).
Данные: Financial PhraseBank, P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala, *«Good debt or bad debt: Detecting semantic orientations in economic texts»*, JASIST, 2014; лицензия CC BY-NC-SA 3.0.</sub>
