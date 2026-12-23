import pandas as pd
from spacy.lang.ca.tokenizer_exceptions import period
from statsmodels.tsa.seasonal import STL
import matplotlib.pyplot as plt

# Повторно загрузим объединённый файл
merged = pd.read_excel("assets/traffic/traffic_2014_2025.xlsx")
# merged = pd.read_csv("merged_traffic_and_sentiment-2.csv")

# Преобразуем дату
merged["date"] = pd.to_datetime(merged["date"])

# Установим дату как индекс и отсортируем
ts = merged.set_index("date").sort_index()

# Берем основной временной ряд для STL-декомпозиции
series = ts["Passengers_International"]

# Запускаем STL-декомпозицию
stl = STL(series, period=12, seasonal=13, robust=True)
result = stl.fit()

merged["residuals"] = result.resid.values

merged["trend_passengers"] = result.trend

# Визуализация компонентов
result.plot()
plt.suptitle("STL-декомпозиция международного пассажиропотока", fontsize=14)
plt.tight_layout()
plt.show()


# # Строим сами остатки
# plt.figure(figsize=(12, 5))
# plt.plot(result.resid)
# plt.title("Остатки после STL разложения")
# plt.xlabel("Дата")
# plt.ylabel("Остаток")
# plt.grid()
# plt.show()

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# # ACF
# plot_acf(result.resid, lags=50, alpha=0.05, title='ACF Остатков')
# plt.show()
#
# # PACF
# plot_pacf(result.resid, lags=30,  alpha=0.05, title='PACF Остатков')
# plt.show()


#
# cols = [
#     "date", "residuals",
#     "lenta_title_sentiment", "lenta_text_sentiment",
#     "ato_title_sentiment", "ato_text_sentiment",
#     "a21_title_sentiment", "a21_text_sentiment"
# ]
#
# # Отфильтруем пустые даты (где ещё не было новостей, например до 2020 года)
# correlation_df = merged[cols].dropna()
#
# # Посчитаем корреляцию Пирсона
# correlation_matrix = correlation_df.corr()
#
# print(correlation_matrix.to_string())
#
#
merged["residuals"] = result.resid.values

merged["trend_passengers"] = result.trend

import seaborn as sns
#
# # Чтобы сделать красиво — немного переименуем столбцы для легенд графиков
pretty_names = {
    "lenta_title_sentiment": "Lenta (заголовки)",
    "lenta_text_sentiment": "Lenta (тексты)",
    "ato_title_sentiment": "ATO (заголовки)",
    "ato_text_sentiment": "ATO (тексты)",
    "a21_title_sentiment": "Aviation21 (заголовки)",
    "a21_text_sentiment": "Aviation21 (тексты)",
}
#
# # Строим сетку графиков остатков против каждого источника
# plt.figure(figsize=(16, 12))
#
# for i, (col, name) in enumerate(pretty_names.items(), 1):
#     plt.subplot(3, 2, i)
#     sns.regplot(data=correlation_df, x=col, y="residuals", ci=None, scatter_kws={'s': 30, 'alpha': 0.7})
#     plt.title(f"Остатки vs {name}")
#     plt.xlabel("Средняя тональность")
#     plt.ylabel("Остатки")
#
# plt.tight_layout()
# plt.show()

# Сначала отсортируем по дате, чтобы избежать возможных проблем со сдвигами

# merged = merged.sort_values("date").reset_index(drop=True)
#
# # Вычисляем годовую разницу по Passengers_thousands (P_t - P_{t-12})
# merged["year_diff_passengers"] = merged["Passengers_thousands"].diff(12)
#
# # Теперь сдвигаем все новостные признаки на 1 месяц назад (лаг 1)
# for col in pretty_names.keys():
#     merged[col + "_lag1"] = merged[col].shift(1)
#
# # Оставляем только те строки, где есть все нужные данные (после дифференцирования и сдвигов)
# lag_df = merged.dropna(subset=["year_diff_passengers"] + [col + "_lag1" for col in pretty_names.keys()])
#
# # Посчитаем корреляции между годовой разницей и лаговыми тональностями
# lag_corr = lag_df[[
#                       "year_diff_passengers"
#                   ] + [col + "_lag1" for col in pretty_names.keys()]].corr()
#
# lag_corr["year_diff_passengers"].sort_values(ascending=False)
#
# print(lag_corr["year_diff_passengers"].to_string())


# # попытка вычесть трендовую состовляющую
# merged["year_diff_corrected"] = merged["year_diff_passengers"] - merged["trend_passengers"].diff(12)
# lag_df["year_diff_corrected"] = merged.loc[lag_df.index, "year_diff_corrected"]




# # Я выберу 6 признаков для красоты, как и раньше (но с лагами)
# lag_pretty_names = {
#     "lenta_title_sentiment_lag1": "Lenta (заголовки, лаг -1)",
#     "lenta_text_sentiment_lag1": "Lenta (тексты, лаг -1)",
#     "ato_title_sentiment_lag1": "ATO (заголовки, лаг -1)",
#     "ato_text_sentiment_lag1": "ATO (тексты, лаг -1)",
#     "a21_title_sentiment_lag1": "Aviation21 (заголовки, лаг -1)",
#     "a21_text_sentiment_lag1": "Aviation21 (тексты, лаг -1)",
# }
#
# plt.figure(figsize=(16, 12))
# for i, (col, name) in enumerate(lag_pretty_names.items(), 1):
#     plt.subplot(3, 2, i)
#     sns.regplot(data=lag_df, x=col, y="year_diff_passengers", ci=None, scatter_kws={'s': 30, 'alpha': 0.7})
#     plt.title(f"Годовая разница vs {name}")
#     plt.xlabel("Тональность (прошлый месяц)")
#     plt.ylabel("Годовая разница (тыс. пассажиров)")
#
#     # plt.subplot(3, 2, i)
#     # sns.regplot(data=lag_df, x=col, y="year_diff_corrected", ci=None, scatter_kws={'s': 30, 'alpha': 0.7})
#     # plt.title(f"Коррекция от тренда: ΔP (очищ.) vs {name}")
#     # plt.xlabel("Тональность (прошлый месяц)")
#     # plt.ylabel("ΔP скорректированная")
#
# plt.tight_layout()
# plt.show()




