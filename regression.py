# Повторная загрузка данных после сброса окружения (загружаем все нужные файлы)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL
import statsmodels.api as sm

# Загружаем объединённый файл
merged_path = "merged_traffic_and_sentiment-2.csv"
merged = pd.read_csv(merged_path, parse_dates=["date"])

# Сортировка по дате
merged = merged.sort_values("date").reset_index(drop=True)

# Вычисляем годовые разницы
merged["year_diff_passengers"] = merged["Passengers_thousands"].diff(12)

# Задаем словарь тональностей для лагов
pretty_names = {
    "lenta_title_sentiment": "Lenta (заголовки)",
    "lenta_text_sentiment": "Lenta (тексты)",
    "ato_title_sentiment": "ATO (заголовки)",
    "ato_text_sentiment": "ATO (тексты)",
    "a21_title_sentiment": "Aviation21 (заголовки)",
    "a21_text_sentiment": "Aviation21 (тексты)",
}

# Создаем лаги (сдвиг тональностей на 1 месяц назад)
for col in pretty_names.keys():
    merged[col + "_lag1"] = merged[col].shift(1)

# Формируем датафрейм для лагового анализа
lag_df = merged.dropna(subset=["year_diff_passengers"] + [col + "_lag1" for col in pretty_names.keys()])

# Теперь наконец строим регрессию на исходных разностях:
X = lag_df["ato_text_sentiment_lag1"]
y = lag_df["year_diff_passengers"]
X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()

model_summary = model.summary()
print(model_summary)
