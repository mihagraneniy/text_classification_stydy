# Сравнение моделей (день 4)

Выбор лучшей — по macro F1 на 5-fold CV внутри train; test (452 текста) — для итоговой оценки.

| name | description | cv_macro_f1 | cv_std | cv_macro_f1_delta_% | test_macro_f1 | test_macro_f1_delta_% | f1_negative | f1_neutral | f1_positive |
|---|---|---|---|---|---|---|---|---|---|
| word_char_lr_tuned | word_char_lr + подбор C ∈ {0.3, 1, 3, 10, 30} (GridSearchCV внутри train) | 0.8623 | 0.0142 | +16.1 | 0.8826 | +9.7 | 0.8264 | 0.9567 | 0.8646 |
| word_char_svc | слова + символы + LinearSVC (balanced, калибровка для вероятностей) | 0.8614 | 0.0102 | +15.9 | 0.9019 | +12.1 | 0.8739 | 0.9622 | 0.8696 |
| word_char_lr | слова(1,2) + символы char_wb(2,5) + balanced LogReg | 0.8402 | 0.0134 | +13.1 | 0.8807 | +9.5 | 0.8438 | 0.9477 | 0.8507 |
| keep_numbers | как lr_balanced, но числа не заменяются на 'num' | 0.8030 | 0.0229 | +8.1 | 0.8715 | +8.3 | 0.8361 | 0.9474 | 0.8312 |
| lr_balanced | baseline + class_weight='balanced' | 0.8029 | 0.0207 | +8.1 | 0.8594 | +6.8 | 0.8226 | 0.9382 | 0.8174 |
| ngram_13_sublinear | TF-IDF(1,3), sublinear_tf, min_df=2 + balanced LogReg | 0.7995 | 0.0166 | +7.6 | 0.8846 | +10.0 | 0.8618 | 0.9514 | 0.8407 |
| baseline | TF-IDF(1,2) + LogReg (день 3) | 0.7430 | 0.0225 | +0.0 | 0.8044 | +0.0 | 0.7200 | 0.9331 | 0.7602 |
| complement_nb | TF-IDF(1,2) + ComplementNB (рассчитан на дисбаланс) | 0.6883 | 0.0398 | -7.4 | 0.7496 | -6.8 | 0.5870 | 0.9267 | 0.7352 |
