# Error analysis — word_char_lr_tuned

Сгенерировано `python -m finnews_sentiment.models.error_analysis` (ноутбук `notebooks/05_error_analysis.ipynb`).

## Метрики на test
Accuracy **0.9159**, macro F1 **0.8826**, ошибок: **38** из 452.

| index | precision | recall | f1 | support |
|---|---|---|---|---|
| negative | 0.833 | 0.820 | 0.826 | 61.000 |
| neutral | 0.957 | 0.957 | 0.957 | 277.000 |
| positive | 0.861 | 0.868 | 0.865 | 114.000 |

## Confusion matrix
![confusion matrix](figures/confusion_matrix.png)

| index | pred negative | pred neutral | pred positive |
|---|---|---|---|
| true negative | 50 | 1 | 10 |
| true neutral | 6 | 265 | 6 |
| true positive | 4 | 11 | 99 |

## Типы ошибок
| index | n_errors |
|---|---|
| positive → neutral | 11 |
| negative → positive | 10 |
| neutral → negative | 6 |
| neutral → positive | 6 |
| positive → negative | 4 |
| negative → neutral | 1 |

## Категории текстов: где модель ошибается чаще
`lift` — во сколько раз доля ошибок в категории выше средней по test.

| category | description | n_test | n_errors | error_rate | share_of_errors | lift |
|---|---|---|---|---|---|---|
| comparison | сравнение двух величин/периодов (from … to, compared with, year earlier) | 113 | 9 | 0.080 | 0.237 | 0.950 |
| decrease_word | есть слово падения (fell, declined, loss, cut …) | 79 | 13 | 0.165 | 0.342 | 1.960 |
| increase_word | есть слово роста (rose, increased, up, record …) | 86 | 5 | 0.058 | 0.132 | 0.690 |
| mixed_direction | есть и слово роста, и слово падения | 8 | 2 | 0.250 | 0.053 | 2.970 |
| polarity_flip | издержки/убытки + направление (costs fell = хорошо, loss widened = плохо) | 31 | 7 | 0.226 | 0.184 | 2.690 |
| no_cue | нет ни слова роста, ни слова падения — тональность неявная | 295 | 22 | 0.075 | 0.579 | 0.890 |
| cost_or_loss | упомянуты издержки, убытки, долг | 34 | 7 | 0.206 | 0.184 | 2.450 |
| negation | есть отрицание (not, no, without, n't) | 20 | 1 | 0.050 | 0.026 | 0.590 |
| has_number | есть числа | 283 | 26 | 0.092 | 0.684 | 1.090 |
| ALL | весь test | 452 | 38 | 0.084 | 1.000 | 1.000 |

## Примеры ошибок (до 3 самых уверенных на каждый тип)
| error_type | confidence | text | categories |
|---|---|---|---|
| negative → neutral | 0.475 | Pharmaceuticals group Orion Corp reported a fall in its third-quarter earnings that were hit by larger expenditures on R&D and marketing . | decrease_word, polarity_flip, cost_or_loss |
| negative → positive | 0.963 | In the third quarter of fiscal 2008 Efore swung to a net loss of EUR 400,000 versus a net profit of EUR 200,000 for the corresponding period of fiscal 2007 . | comparison, decrease_word, polarity_flip, cost_or_loss, has_number |
| negative → positive | 0.899 | Finnish power supply solutions and systems provider Efore Oyj said its net loss widened to 3.2 mln euro $ 4.2 mln for the first quarter of fiscal 2006-2007 ending October 31 , 2007 from 900,000 euro $ 1.2 mln for the same period of fiscal 2005-06 . | comparison, decrease_word, increase_word, mixed_direction, polarity_flip, cost_or_loss, has_number |
| negative → positive | 0.879 | The company said that sales in the three months to the end of March slid to EUR86 .4 m US$ 113.4 m from EUR91 .2 m last year . | comparison, decrease_word, has_number |
| neutral → negative | 0.721 | Microsoft last week also issued the first patch for the Windows 7 operating system beta it had released days earlier . | no_cue, has_number |
| neutral → negative | 0.685 | After non-recurring items of EUR 177mn , profit amounted to EUR 20mn . | no_cue, has_number |
| neutral → negative | 0.610 | Helsinki 19 May 2010 - Finnish company Lemminkainen Oyj ( HEL : LEM1S ) said today that it will construct an office building at Toolonlahti in downtown Helsinki , without disclosing financial details . | no_cue, negation, has_number |
| neutral → positive | 0.762 | says Brian Burton , Head of IT Security , Vodafone UK . | no_cue |
| neutral → positive | 0.747 | The mill 's raw material need will increase by 100,000 m3 of wood . | increase_word, has_number |
| neutral → positive | 0.593 | The offer of some 30 million shares aimed to raise more than  x20ac 500 million US$ 640 million , was expected to be completed by Oct. 9 , Outokumpu said . | no_cue, has_number |
| positive → negative | 0.998 | Unit costs for flight operations fell by 6.4 percent . | decrease_word, polarity_flip, cost_or_loss, has_number |
| positive → negative | 0.592 | Finnish flexible packaging manufacturer Suominen Corporation reports net sales of EUR 54.5 mn in the first quarter of 2008 , compared with EUR 54.3 mn a year earlier . | comparison, no_cue, has_number |
| positive → negative | 0.566 | Finnish airline Finnair has won a deal with the UK public sector to be the official airline for flights from London Heathrow to Osaka in Japan , as well as flights between Manchester in the UK and Helsinki in Finland . | comparison, no_cue |
| positive → neutral | 0.902 | Systeemitiimi 's sales and project resources will also be strengthened , director Paul Skogberg said . | no_cue |
| positive → neutral | 0.871 | The company also said that in Poland a profitability program has been launched at the Oborniki steel frame and sandwich panel plant . | no_cue |
| positive → neutral | 0.822 | Both the net sales and operating profit were record high in the company 's history . | increase_word |

## Самые весомые слова каждого класса
| rank | negative | neutral | positive |
|---|---|---|---|
| 1 | decreased (4.51) | is (3.36) | up (3.82) |
| 2 | down (4.32) | and operating (1.84) | up from (3.45) |
| 3 | fell (3.90) | and an (1.55) | rose (3.31) |
| 4 | pretax loss (3.04) | percent of (1.52) | increased (3.14) |
| 5 | decreased to (2.66) | and (1.41) | grew (2.53) |
| 6 | loss totalled (2.50) | mn and (1.36) | rose to (2.46) |
| 7 | down from (2.38) | be (1.29) | increase (2.39) |
| 8 | mn in (2.26) | an operating (1.25) | mn compared (2.29) |
| 9 | to profit (2.24) | profit eur (1.23) | mn up (2.16) |
| 10 | loss totaled (2.01) | eps amounted (1.21) | profit rose (1.94) |
| 11 | num compared (1.92) | range (1.18) | to (1.89) |
| 12 | fell to (1.89) | will be (1.07) | year (1.84) |
| 13 | operating loss (1.89) | mln and (1.05) | from eur (1.76) |
| 14 | profit fell (1.67) | group net (0.96) | num up (1.73) |
| 15 | fall (1.66) | the (0.95) | from (1.67) |

## Проверка на более шумной разметке (sentences_66agree)
| subset | n | accuracy | macro_f1 | f1_negative | f1_neutral | f1_positive |
|---|---|---|---|---|---|---|
| sentences_66agree без train | 2404 | 0.714 | 0.611 | 0.484 | 0.805 | 0.544 |
| только спорные (нет в allagree) | 1952 | 0.667 | 0.530 | 0.351 | 0.774 | 0.464 |

## Выводы
**Итог.** 38 ошибок из 452 (8.4%), macro F1 0.883. По сравнению с baseline ошибок стало меньше в 1.6 раза (60 → 38),
главное — negative → positive (19 → 10) и positive → neutral (28 → 11). Цена class_weight="balanced": модель стала
чаще видеть тональность в нейтральных текстах (neutral → negative 1 → 6, neutral → positive 4 → 6).

**Основные failure cases**

1. **Падение показателя в сравнении с прошлым периодом → positive** (negative → positive, 10 ошибок — самый частый и самый
   дорогой тип). *«sales … slid to EUR86.4 m from EUR91.2 m»*, *«net loss widened to … from …»*, *«loss per share … against EPS …»*.
   Модель видит «хорошие» финансовые слова (*net sales, profit, EPS, first quarter*) и почти не учитывает, какое из двух чисел
   больше. Мешок слов не понимает сравнение «from X to Y». Тексты со словами падения — ошибки в 2 раза чаще среднего.
2. **Издержки и убытки переворачивают смысл** (polarity flip): *«Unit costs fell by 6.4 percent»* — это хорошо, а модель
   ставит negative, потому что *fell* — сильное negative-слово; *«loss widened»* — плохо, хотя *widened* похоже на рост.
   Категория «издержки/убытки + направление» — ошибки в 2.7 раза чаще среднего.
3. **Неявный позитив → neutral** (positive → neutral, 11 ошибок): *«Both the net sales and operating profit were record high»*,
   *«Viking Line manages well with its current ferries»*, *«signed a long-term manufacturing supply deal»*. Явных слов роста нет —
   нужна предметная логика (контракт, рекорд, расширение клиентской базы = хорошо).
4. **Нейтральные отчёты с цифрами → positive / negative** (neutral → *, 12 ошибок): *«net sales totalled EUR 50.0 mn and
   operating profit EUR 4.7 mn»*. Факт без сравнения размечен как neutral, а модель реагирует на *profit*, *cash flow*.
5. **Случайные корреляции на маленьком датасете**: *«Microsoft … issued the first patch»* → negative,
   *«says Brian Burton, Head of IT Security»* → positive.

**Отрицания и числа сами по себе — не проблема:** в текстах с отрицаниями ошибок даже меньше среднего (5%), а «есть числа»
почти на среднем уровне — проблема не в числах, а в их сравнении.

**Уверенность.** Средняя уверенность на ошибках 0.63, на верных — 0.94. При пороге 0.9 модель отвечает на 76% текстов
с accuracy 99.1% (3 ошибки), при пороге 0.7 — на 89% с accuracy 97%. Неуверенные ответы можно отдавать на ручную проверку.

**Шумная разметка (66agree).** На предложениях, которые модель не видела, macro F1 падает с 0.883 до **0.611** (2404 текста), а на «спорных» (их нет в allagree, разметчики не были единогласны) — до **0.530** (1952 текста). Почти все ошибки — уход в neutral: positive → neutral 375 из 598 (recall positive 0.36), negative → neutral 120 из 211 (recall negative 0.26); precision при этом заметно выше recall — модель не путает знак, а не замечает тональность. Причины: (1) в спорных текстах тональность слабее и неявная, а модель училась только на однозначных примерах; (2) в allagree почти нет части лексики — увольнения и закрытия (*«325 employees loose their jobs»*, *«close two of the three lines»*, *«lay-offs will affect 240 people»*) модель называет neutral с уверенностью 0.998; (3) сама разметка шумнее — часть «ошибок» спорна и для людей. Важно: самые грубые ошибки здесь **уверенные**, поэтому порог уверенности защищает только на текстах, похожих на allagree. Итог: macro F1 ≈ 0.88 справедлив для однозначных формулировок; на реальном потоке новостей стоит ожидать ближе к 0.6, и главный резерв — обучение на 66agree/75agree.

**Что улучшать дальше**
- признаки направления: разбирать «from X to Y», «X versus Y» и сравнивать числа; флаги «издержки/убытки + рост/падение»;
- финансовый словарь тональности (например, Loughran–McDonald) как дополнительные признаки;
- контекстные модели (FinBERT и др.) — понимают «costs fell» и «loss widened» без ручных правил;
- больше данных: дообучение на 66agree/75agree (осторожно, разметка шумнее);
- в продукте — порог уверенности и ручная проверка неуверенных ответов.
