# Проект

Статус на 2026-12-10: эксперименты выполнены (см. README.md и ветку `results`). Гипотеза про аугментацию подтверждена для шума и сжатия, но НЕ для In-the-Wild и незнакомых кодеков. Осталось: отчёт, model card, слайды, демо.

Тема одобрена преподавателем (07.12.2026). Точную формулировку сверить с поданной.

## Research question (черновик)
Can a lightweight model trained on one benchmark detect synthetic and manipulated speech it has not seen: new generators, real-world recordings and compressed audio?

## Hypothesis (черновик)
Augmentation with compression and noise lowers EER on unseen data at a small cost on clean data.

## Объём
Основное:
- обучение на ASVspoof 2019 LA, тест на In-the-Wild;
- устойчивость к сжатию и шуму;
- незнакомый кодек (подвыборка Codecfake).
Если останется время: частичные подмены (PartialSpoof), другие языки (MLAAD, свои казахские клоны для теста).

## Модели
Под требования курса нужны MLP/CNN, рекуррентная модель, autoencoder, compact Transformer в заданиях;
для проекта: классический baseline (LFCC + логистическая регрессия или GMM), небольшая CNN, AASIST (~0.298M параметров), своя компактная модель.

## Нельзя заявлять
- «первый детектор» (для казахского и русского уже есть QALQAN Voice);
- что модель ловит любые фейки.

## Этика
Голоса клонировать только свой или с согласия человека. Клоны использовать только для теста и не публиковать.
