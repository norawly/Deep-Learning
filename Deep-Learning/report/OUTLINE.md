# Report outline (6-10 pages) + model card + slides

Структура под критерии оценки: 10% вопрос/threat model, 20% данные/baseline/валидность,
20% реализация, 25% метрики/ошибки/robustness, 25% демо. Текст в сдачу — на английском.
Числа брать ТОЛЬКО из results/SUMMARY.md и results/all_metrics.csv (не из памяти).

## 1. Introduction & threat model (0.5 стр.)
- Вопрос: можно ли обнаруживать синтетическую/изменённую речь лёгкой моделью (<1 M параметров)?
- Threat model: кто атакует (TTS/VC, кодеки), что видит детектор (4 с, 16 kHz, моно), что НЕ покрыто.
- Гипотеза и критерий успеха (заранее, до цифр).

## 2. Related work (1 стр.) — notes/related-work.md
- 6-10 статей, цитировать только прочитанные. AASIST — взят официальный код (third_party/SOURCE.md).
- Пробел: обобщение за пределы ASVspoof 2019.

## 3. Data & protocol (1 стр.)
- ASVspoof2019 LA: train/dev/eval как в оригинале, не смешивать.
- Test-only: In-the-Wild; Codecfake C1-C3 (ВЫБОРКА 1500+1500 на подмножество, не весь набор — написать явно).
- Порог выбран на LA dev (точка EER) и применён к тестам без изменений.
- Метрики: EER (главная), PR-AUC, F1, precision, recall, FPR; spoof = положительный класс; параметры, латентность CPU/GPU.
- Диагностика «тишины»: la_eval_sub_trim.

## 4. Models (1 стр.)
- B0: LFCC+LR (81 параметр), LFCC+GMM (64 компоненты).
- B1: AASIST (297 866 параметров).
- TriBranch (504 533): ветка A (SincConv+ResNet1D по сырой волне), B (log-mel CNN), C (просодия + BiGRU), гейт-внимание с весами веток на каждый пример.
- Ablation: AB, AC, BC, A, B, C. TriBranch+aug: RawBoost-подобный шум + случайный кодек.
- Обучение: Adam, AMP fp16, косинусный lr, ранняя остановка по dev EER, фиксированные сиды.

## 5. Results (2 стр.)
- Таблица 1: dev/LA/ITW EER, параметры, латентность (tb: mean ± std, n=3; остальные — 1 сид, сказать прямо).
- Таблица 2: Codecfake C1-C3.
- Рис.: training_curves, model_comparison_tests.
- Честно: TriBranch 7,2 ± 0,6 % на LA против AASIST 3,5 %; на ITW/Codecfake все модели 30-70 % (≈ случайность).

## 6. Ablation & robustness (1,5 стр.)
- Ablation-таблица; вывод по веткам (B даёт почти всё на LA; C лучше на ITW) — с оговоркой про 1 сид.
- Robustness: рис. robustness.png (шум 20/10/5 dB, MP3, Opus, телефон 8 kHz); эффект аугментации.
- Silence shortcut: рост EER после обрезки тишины.

## 7. Error analysis & interpretability (1 стр.)
- Веса веток (branch_weights_tb_s0.png), t-SNE (tsne_tb_s0.png), примеры ошибок из results/probe.
- Человеческий тест: tools/listening_test.py -> results/human_test.csv (если успеете).

## 8. Limitations & ethics (0.5 стр.)
- Нет обобщения; 1 сид у AASIST и ablation; выборка Codecfake; без тюнинга на тесте.
- Голоса не клонировались; только публичные данные. Раскрытие ИИ: notes/AI_USE_LOG.md.

## 9. Contribution statement + reproducibility
- Кто что сделал (вклад подтверждается git), команда запуска (README), версии, сиды.

## Model card (1 стр., отдельный файл report/MODEL_CARD.md)
- Назначение, вход/выход (score = logit_spoof - logit_bona), порог, данные, метрики, ограничения (НЕ для реального применения), риски.

## Слайды (6-8) и демо (до 7 мин)
1 вопрос+threat model; 2 данные/протокол; 3 модели; 4 результаты LA; 5 провал на ITW/Codecfake; 6 ablation+robustness; 7 демо; 8 ограничения.
Демо: прогнать 2-3 файла (bona / TTS / ITW) и показать score, решение, веса веток. Защита на английском.
