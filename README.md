# Лаб. работа 3 (трек A, вариант 17): отбор признаков классификатора, NSGA-II

Критерии: минимум ошибки k-NN на валидации и минимум числа признаков. NSGA-II реализован вручную.

## Установка
python -m venv .venv
.venv\Scripts\activate        (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

## Запуск
python main.py --config config.json --runs 20 --seed0 0 --out results

## Результаты (папка results/)
runs.csv, summary.md, representative.csv, dataset.csv,
pareto_front.png, convergence.png, hv_boxplot.png
Результат воспроизводим: seed данных = 2026, seed запусков = 0..19.