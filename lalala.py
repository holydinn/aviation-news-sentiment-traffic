import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

# df_title = pd.read_csv("assets/lenta/lenta_title_sentiment.csv")
# df = pd.read_csv("assets/lenta/lenta_text_sentiment.csv")
#
# df['sentiment_label_title'] = df_title['sentiment_label_title']
# df['sentiment_score_title'] = df_title['sentiment_score_title']
# df['sentiment_index_title'] = df_title['sentiment_index_title']

# df.to_csv("assets/lenta/lenta_sentiment.csv", index=False)

# monthly_stats = pd.read_csv("assets/news_monthly_text_sentiment.csv")
# monthly_stats_title = pd.read_csv("assets/news_monthly_title_sentiment.csv")
#
# monthly_stats['avg_sentiment_title'] = monthly_stats_title['avg_sentiment']
# monthly_stats['negative_news_title'] = monthly_stats_title['negative_news']
# monthly_stats['positive_news_title'] = monthly_stats_title['positive_news']
# monthly_stats['neutral_news_title'] = monthly_stats_title['neutral_news']
#
# monthly_stats.rename(columns={'total_news_text': 'total_news'}, inplace=True)
#
# monthly_stats.to_csv("news_monthly_lenta.csv", index=False)

# df1 = pd.read_excel("assets/traffic/traffic_2019_2025.xlsx")
# df1.to_csv("traffic_2019_2025.csv")


# df = pd.read_csv("merged_traffic_and_sentiment-with_avg-and-pass-resid.csv",parse_dates=['date'])
df = pd.read_csv("assets/lenta/news_monthly_lenta.csv",parse_dates=['month'])
df['date']=df['month']
# df["lenta_sentiment"] = 0.7 * df["lenta_title_sentiment"] + 0.3 * df["lenta_text_sentiment"]
# df["ato_sentiment"] = 0.7 * df["ato_title_sentiment"] + 0.3 * df["ato_text_sentiment"]
# df["a21_sentiment"] = 0.7 * df["a21_title_sentiment"] + 0.3 * df["a21_text_sentiment"]

# df.to_csv("merged_traffic_and_sentiment-with_avg.csv", index=False)

plt.figure(figsize=(12, 6))
# plt.plot(df['date'], df['lenta_title_sentiment_diff'], label='Дифференцированная тональность текстов Lenta.ru', marker='o')
# plt.plot(df['date'], df['lenta_text_sentiment'], label='Тональность Lenta.ru текст', marker='o')
plt.plot(df['date'], df['positive_news_text'], label='Положительные тексты', marker='o')
plt.plot(df['date'], df['negative_news_text'], label='Негативные тексты', marker='o')
plt.plot(df['date'], df['positive_news_title'], label='Положительные заголовки', marker='o')
plt.plot(df['date'], df['negative_news_title'], label='Негативные заголовки', marker='o')
# plt.plot(df['date'], df['ato_sentiment'], label='Тональность ATO.ru', marker='o')
# plt.plot(df['date'], df['ato_text_sentiment'], label='Тональность ATO.ru текст', marker='o')
# plt.plot(df['date'], df['ato_title_sentiment'], label='Тональность ATO.ru заголовок', marker='o')
# plt.plot(df['date'], df['a21_sentiment'], label='Тональность aviation21.ru', marker='o')
# plt.plot(df['date'], df['a21_text_sentiment'], label='Тональность «Авиация России» текст', marker='o')
# plt.plot(df['date'], df['a21_title_sentiment'], label='Тональность «Авиация России» заголовок', marker='o')

# plt.title("Средняя тональность новостей «Авиация России»")
plt.title("Количество новостей Lenta.ru по тональностям по месяцам")
# plt.ylabel("Среднее значение тональности")
plt.ylabel("Количество новостей")
plt.xlabel('Месяц')
ax = plt.gca()

ax.xaxis.set_major_locator(mdates.MonthLocator())  # каждый месяц
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))  # формат например: Jan 2023
plt.xticks(rotation=90)
plt.grid()
plt.tight_layout()
plt.legend()
# plt.savefig("sentiment_trend.png")
plt.show()


# Функция для теста ADF и компактного вывода
def adf_test(series, name):
    result = adfuller(series.dropna())
    print(f"{name}: p-value={result[1]:.4f} -> {'стационарен' if result[1] < 0.05 else 'нестационарен'}")

#
# df_traffic = pd.read_excel("assets/traffic/traffic_2014_2025.xlsx")
# df_traffic['date'] = pd.to_datetime(df_traffic['date'])
# df_traffic_clean = df_traffic.dropna()
# series_total = df_traffic_clean.set_index('date')['Passengers_thousands']
#
# stl_total = STL(series_total, period=12, seasonal=13, robust=True)
# res_total = stl_total.fit()
# df_traffic_clean['Passengers_thousands_resid'] = res_total.resid.values
# # adf_test(df_traffic_clean['Passengers_thousands'], 'Passengers 2014-2025')
# adf_test(df_traffic_clean['Passengers_thousands'].diff(12), 'Passengers 2014-2025 Diff(12)')
# adf_test(df_traffic_clean['Passengers_thousands'].diff(12).diff(1), 'Passengers diff')
# adf_test(df_traffic_clean['Passengers_thousands'].diff(1).diff(12), 'Passengers diff')
# adf_test(df_traffic_clean['Passengers_thousands'].diff(1), 'Passengers diff 1')
# # adf_test(df_traffic_clean['Passengers_International'], 'Passengers International 2014-2025')
# adf_test(df_traffic_clean['Passengers_International'].diff(12), 'Passengers International 2014-2025 Diff(12)')
# # adf_test(df_traffic_clean['Passengers_International'].diff(1).diff(12), 'Passengers_International .diff(12)')
# # adf_test(df_traffic_clean['Passengers_Domestic'], 'Passengers Domestic 2014-2025')
# adf_test(df_traffic_clean['Passengers_Domestic'].diff(12), 'Passengers Domestic 2014-2025 Diff(12)')
# # adf_test(df_traffic_clean['Passengers_Domestic'].diff(1).diff(12), 'Passengers_Domestic .diff(12)')
# # adf_test(df_traffic_clean['Passengers_thousands_resid'], 'Passengers_thousands_resid')
# # df_traffic_clean['Passengers_thousands_diff'] = df_traffic_clean['Passengers_thousands'].diff(12)
# # test = df_traffic_clean[df_traffic_clean['date'] >= '2020-01-01']
# # adf_test(test['Passengers_thousands_diff'], 'Passengers diff')
#
#
# df_traffic_resid = pd.read_csv("assets/traffic/traffic_2014_2025_with_stl_residuals.csv", parse_dates=['date'])
#
#
# plt.figure(figsize=(12, 6))
# # plt.plot(df_traffic_clean['date'], df_traffic_clean['Passengers_thousands'].diff(12), label='Дифференцированный общий пассажиропоток', marker='o')
# # plt.plot(df_traffic_clean['date'], df_traffic_clean['Passengers_International'].diff(12), label='Дифференцированный внешний пассажиропоток', marker='o')
# # plt.plot(df_traffic_clean['date'], df_traffic_clean['Passengers_Domestic'].diff(12), label='Дифференцированный внутренний пассажиропоток', marker='o')
#
# plt.plot(df_traffic_resid['date'], df_traffic_resid['Passengers_thousands_resid'], label='Остатки общего пассажиропотока', marker='o')
# plt.plot(df_traffic_resid['date'], df_traffic_resid['Passengers_International_resid'], label='Остатки внешнего пассажиропотока', marker='o')
# plt.plot(df_traffic_resid['date'], df_traffic_resid['Passengers_Domestic_resid'], label='Остатки внутреннего пассажиропотока', marker='o')
#
#
# plt.title("Остатки пассажиропотока")
# plt.ylabel("Тысяч пассажиров")
# plt.xlabel('Месяц')
#
# # Вот здесь управление осью X
# ax = plt.gca()
# ax.xaxis.set_major_locator(mdates.MonthLocator())  # каждый месяц
# ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))  # формат например: Jan 2023
#
# plt.xticks(rotation=90)
# plt.grid()
# plt.tight_layout()
# plt.legend()
# # plt.savefig("sentiment_trend.png")
# plt.show()
