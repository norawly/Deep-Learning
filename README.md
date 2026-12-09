# Deep Learning in Cybersecurity

Проект по курсу **Deep Learning in Cybersecurity** (AITU, 2026–2027).
Автор: Zhengisbay Nurali, CS-2411.

## Тема

**Development of a Lightweight Deep Learning Model for Detecting Synthetic and Manipulated Speech**

Маленькая модель, которая отличает настоящий голос от синтетического или подделанного: клонирование, TTS, подмена фрагментов. Главный вопрос: работает ли она на данных, которых не видела (другие генераторы, реальные записи, сжатое аудио).

## С чем я работаю

**Датасеты**
- ASVspoof 2019 LA: обучение
- In-the-Wild: только тест на реальных фейках
- Codecfake: проверка на незнакомых кодеках
- по возможности: PartialSpoof, MLAAD

**Модели**
- классический baseline (LFCC + простой классификатор)
- небольшая CNN
- AASIST (~0.3M параметров)
- своя компактная модель

**Инструменты:** Python, PyTorch, Jupyter, scikit-learn, Git

**Метрики:** EER, PR-AUC, F1, FPR, число параметров, время на CPU

## Что нужно сделать

- [x] Тема одобрена преподавателем
- [x] Собраны датасеты и статьи
- [ ] Узнать у преподавателя про использование ИИ
- [ ] Скачать данные
- [ ] Dataset card
- [ ] Обзор 6–10 статей
- [ ] Baseline
- [ ] Своя компактная модель
- [ ] Эксперименты (минимум 3 seed), ablation
- [ ] Проверка на шум, сжатие, незнакомые кодеки
- [ ] Демо
- [ ] Отчёт, model card, слайды
- [ ] Защита (на английском)

## Сроки

| Неделя | Что |
|---|---|
| 2 | тема и гипотеза |
| 5 | Midterm: вопрос, статьи, данные, baseline |
| 10 | Endterm: основные эксперименты, черновик отчёта |
| после | финальная защита |

## Заметки

- Голоса клонирую только свой или с согласия человека.
- ИИ используется только с разрешения преподавателя и записывается в журнал.
- Данные в репозиторий не кладу, только ссылки.

Подробные источники: `resources/SOURCES.md`. Запуск обучения на Windows: `WINDOWS_START_PROMPT.md`.

## Pipeline (Windows, autonomous)
Everything lives in one folder (`C:\DLCS`): `data/`, `cache/`, `runs/`, `results/`, `.venv/`, `tools/ffmpeg/`.
Start: `powershell -ExecutionPolicy Bypass -File pipeline\run_all.ps1` (resumable). Progress: `runs\pipeline.log`, `tensorboard --logdir runs`.
Results: `results/SUMMARY.md`, `results/figures/`, `results/bundle.zip`. Weights/audio are never committed.
