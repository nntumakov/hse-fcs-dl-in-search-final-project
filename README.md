# Поиск по MIRACL-RU

Ищем ответы на вопросы среди 500 000 абзацев русской Википедии. Настройки выбираем на 256 вопросах train, качество сравниваем на 1252 вопросах dev. В срез заранее включили все абзацы из разметки train и dev.

Точный гибрид E5 и BM25 дал лучший nDCG@10 на dev. С IVF fp32 поиск стал быстрее, но на 29 вопросах снизился Recall@100.

| Режим | Имя системы | nDCG@10 на dev | p95 поиска с кодированием вопроса, мс | Пик RSS, MiB |
| --- | --- | ---: | ---: | ---: |
| Основной | fusion-0.75 | 0,77332 | 103,8 | 3720 |
| Быстрый | fusion-ivf-fp32 | 0,77079 | 64,7 | 3693 |
| Экономный | fusion-ivf-int8 | 0,77037 | 79,1 | 2835 |

Время включает кодирование вопроса, поиск и слияние до глубины 1000. Чтение текстов в замер не входит.

На 20 вопросах test-b у точного гибрида nDCG@10 равен 0,27105, у BM25 0,23260. Прямой ответ нашелся в пуле только для 6 вопросов. Перестановочный тест не подтвердил преимущество гибрида (p = 0,5278).

[Презентация](presentation/slides.pdf) и [результаты 16 систем](results/compress/summary/final_quality_cost.csv).

## Ноутбуки

В окружении Python 3.12 установите зависимости из каталога с этим README.

`pip install -r experiments/requirements.txt`

Откройте [сравнение на dev](experiments/notebooks/compress-it2/025-summary.ipynb) или [оценку на test-b](experiments/notebooks/judge-testb/028-graded.ipynb) в Jupyter и запустите все ячейки. Для этих отчетов достаточно таблиц из `results/`.

Для полного прогона нужны Linux, CUDA и доступ к [MIRACL](https://huggingface.co/datasets/miracl/miracl) и [корпусу](https://huggingface.co/datasets/miracl/miracl-corpus). В опытах использовали один поток CPU и seed = 20260605.

1. Выполните [ноутбуки](experiments/notebooks/) 001-024 по порядку.
2. Из `experiments/` запустите замер времени и памяти командой `python -m src.evaluation.final_cost`.
3. Выполните 026, 027 и 029. Из `experiments/` вызовите [write_graded](experiments/src/evaluation/pool.py) с аргументом `Path("../results")`. Для новых пар потребуются оценки судей.
4. Пересоберите отчеты 025 и 028.

## Демо

После подготовки среза и индексов запустите `python service/src/app.py` из каталога с этим README. На http://127.0.0.1:8000 появятся первые 10 результатов поиска по запросу.

После замены среза удалите `data/indexes/passage_offsets.npy` и перезапустите сервис.
