# Анализ связи тональности новостей и пассажиропотока (дипломный проект)

Дипломное исследование влияния новостного фона авиационной отрасли на пассажиропоток авиакомпании. Проект включает полный пайплайн: парсинг новостей с трёх источников (Lenta.ru, ATO.ru, Aviation21.ru), их лемматизацию, оценку тональности заголовков и текстов моделью RuBERT, объединение с помесячными данными пассажиропотока и статистический анализ временных рядов (STL, ADF, кросс-корреляции, тест Грейнджера, ARIMA/SARIMAX, VAR, OLS-регрессия).

## Возможности

- **Парсинг новостей**: асинхронный сбор новостей Lenta.ru (`aiohttp` + `BeautifulSoup`), а также архивов ATO.ru и Aviation21.ru.
- **Обработка текстов**: очистка, токенизация и лемматизация с `spaCy` (`ru_core_news_md`), батчевая обработка больших объёмов с промежуточным сохранением в Parquet.
- **Анализ тональности**: классификация заголовков и текстов моделью `blanchefort/rubert-base-cased-sentiment` (`transformers` + `torch`), агрегация в месячные средние и доли позитивных/негативных/нейтральных новостей.
- **Подготовка данных о пассажиропотоке**: извлечение показателей из Excel (пассажиры, RPK, load factor, всего/международные/внутренние перевозки) за 2014–2025 гг.
- **Анализ временных рядов**: STL-декомпозиция, тесты ADF на стационарность, ACF/PACF, корреляции Пирсона, кросс-корреляции с лагами, тест Грейнджера, SARIMAX/ARIMA, VAR и импульсные отклики (IRF), OLS-регрессия на годовых разностях.
- **Визуализация**: сезонные графики, графики тональности, пассажиропотока, остатков, кросс-корреляций и прогнозов (сохранены в `assets/images/` и корне проекта).

## Структура проекта

### Парсинг и подготовка новостей

| Файл | Назначение |
|------|-----------|
| `lenta_parser.py` | Асинхронный парсер новостей Lenta.ru за указанный год (`--year`), сохраняет CSV в `news-csv/`. |
| `ato_parser.py` | Парсер архива ATO.ru за 2020–2025 гг. в `assets/ato/ato_news.csv`. |
| `aviation21-parser.py` | Парсер категорий Aviation21.ru в `assets/aviation21/`. |
| `news-nlp.py` | Объединение, очистка и анализ новостей Lenta.ru (графики по рубрикам, тегам, месяцам). |
| `ato-lemma.py`, `aviation21-lemma.py` | Очистка и лемматизация новостей ATO.ru и Aviation21.ru. |
| `lemma-batch.py` | Батчевая лемматизация датасета Lenta.ru в Parquet. |
| `bert.py` | Анализ тональности текстов Lenta.ru, помесячная агрегация. |
| `ato_bert.py` | Анализ тональности заголовков и текстов ATO.ru, помесячная агрегация. |
| `aviation21-bert.py` | Анализ тональности Aviation21.ru (в основном закомментирован; строит график по готовым данным). |
| `bert-ex.py` | Небольшой пример использования модели RuBERT. |
| `bert_graphics.py`, `ato-graphics.py` | Дополнительные графики тональности и количества новостей. |

### Данные о пассажиропотоке и объединение

| Файл | Назначение |
|------|-----------|
| `main.py` | Извлекает метрики пассажиропотока из `assets/traffic/traffic.xlsx` и сохраняет `traffic_2019_2025.xlsx`. |
| `season-graphics.py` | Объединяет пассажиропоток и тональности источников, строит сезонные графики, сохраняет `merged_traffic_and_sentiment-2`. |
| `merged_graphics.py` | Двухосевой график пассажиропотока и количества негативных новостей. |
| `mean-year-table.py` | Расчёт средних значений по месяцам и годам (`monthly_yearly_avg.csv`). |

### Статистический анализ и моделирование

| Файл | Назначение |
|------|-----------|
| `analisys.py` | Основной скрипт анализа: ADF, STL, ACF/PACF, Пирсон, кросс-корреляции, Грейнджер, SARIMAX/ARIMA, VAR, IRF. |
| `stl.py` | STL-декомпозиция международного пассажиропотока (2014–2025). |
| `arima2020.py` | Прогноз SARIMAX на 2020–2025 с оценкой RMSE. |
| `regression.py` | OLS-регрессия годовых разностей пассажиропотока на лаговую тональность. |
| `graphics.py` | Графики пассажиропотока, его разностей и load factor. |
| `lalala.py` | Вспомогательные графики и тесты ADF по разным рядам. |

### Данные и результаты

| Путь | Содержимое |
|------|-----------|
| `news-csv/` | Сырые выгрузки новостей Lenta.ru по годам (файлы большого размера). |
| `assets/traffic/` | Исходные и подготовленные данные пассажиропотока (Excel/CSV). |
| `assets/lenta/`, `assets/ato/`, `assets/aviation21/` | Очищенные новости, леммы, тональности и помесячные агрегаты. |
| `assets/lenta-lemmas/`, `assets/lenta-text-sentiment/` | Промежуточные Parquet/CSV с леммами и результатами RuBERT (очень большие файлы). |
| `assets/granger/`, `assets/var/`, `assets/correlation/` | Результаты тестов Грейнджера, VAR и корреляционного анализа. |
| `assets/images/` | Сохранённые графики (STL, ACF/PACF, ARIMA, кросс-корреляции и др.); основные графики из корня проекта перенесены в `assets/images/plots/`. |
| `merged_traffic_and_sentiment*.csv`, `granger_results_*.csv`, `var_results_*.csv`, `yearly_means.csv`, `monthly_yearly_avg.csv` | Сводные таблицы и результаты расчётов. |

## Требования

- Python 3.12 (используется виртуальное окружение `.venv`)
- Основные библиотеки: `pandas`, `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn`, `openpyxl`, `pmdarima`
- NLP: `torch`, `transformers`, `spacy` + модель `ru_core_news_md`, `pymorphy3`, `tqdm`, `pyarrow`
- Парсинг: `aiohttp`, `beautifulsoup4`

Установка:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scipy scikit-learn statsmodels matplotlib seaborn openpyxl pmdarima
pip install torch transformers spacy tqdm pyarrow aiohttp beautifulsoup4 pymorphy3
python -m spacy download ru_core_news_md
```

## Порядок запуска

Скрипты используют относительные пути к данным, поэтому запускать их нужно из корня проекта. Полный пайплайн:

1. Сбор новостей: `lenta_parser.py --year 2024`, `ato_parser.py`, `aviation21-parser.py`.
2. Подготовка текстов: `news-nlp.py`, `ato-lemma.py`, `aviation21-lemma.py`, `lemma-batch.py`.
3. Тональность: `bert.py`, `ato_bert.py`, `aviation21-bert.py`.
4. Пассажиропоток: `main.py`.
5. Объединение: `season-graphics.py`, `mean-year-table.py`.
6. Анализ: `stl.py`, `arima2020.py`, `regression.py`, `analisys.py`, `graphics.py`.

```bash
.venv\Scripts\python.exe main.py
.venv\Scripts\python.exe lenta_parser.py --year 2024
.venv\Scripts\python.exe ato_parser.py
.venv\Scripts\python.exe aviation21-parser.py
.venv\Scripts\python.exe bert.py
.venv\Scripts\python.exe ato_bert.py
.venv\Scripts\python.exe analisys.py
```

## Примечания

- Часть скриптов (`analisys.py`, `aviation21-bert.py`, `lalala.py`, `news-nlp.py`, `stl.py`) содержит закомментированные альтернативные варианты анализа и построения графиков — активный сценарий задаётся раскомментированием нужных блоков.
- В проекте есть файлы очень большого размера (несколько ГБ: `assets/lenta/*.csv`, `assets/lenta-lemmas/*`, `news-csv/*`). Они исключены из git через `.gitignore` вместе с `.venv/`, `.idea/`, промежуточными Parquet/XLSX и логами.
- Для оценки тональности при первом запуске `transformers` скачивает модель `blanchefort/rubert-base-cased-sentiment` из Hugging Face, а для лемматизации нужна установленная модель spaCy `ru_core_news_md`.
- Хардкод токенов и API-ключей в скриптах не обнаружен.
