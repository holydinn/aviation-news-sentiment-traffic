import pandas as pd
import matplotlib.pyplot as plt
import calendar

# Загрузка данных
traffic = pd.read_csv("assets/traffic/traffic_2019_2025.csv", parse_dates=["date"])
traffic['month'] = traffic['date'].dt.to_period('M').dt.to_timestamp()
lenta = pd.read_csv("assets/lenta/news_monthly_lenta.csv", parse_dates=["month"])
ato = pd.read_csv("assets/ato/ato_monthly_sentiment.csv", parse_dates=["month"])
aviation21 = pd.read_csv("assets/aviation21/aviation21_monthly_sentiment.csv", parse_dates=["month"])

# Добавление признаков года и месяца
for df in [traffic, lenta, ato, aviation21]:
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["month_name"] = df["month_num"].apply(lambda x: calendar.month_abbr[x])
    df["month_name"] = pd.Categorical(df["month_name"], categories=calendar.month_abbr[1:], ordered=True)

# Объединение датафреймов
merged = traffic.copy()
merged = merged.merge(lenta[["month", "avg_sentiment_title", "avg_sentiment_text"]],
                      on="month", how="left", suffixes=('', '_lenta'))
merged = merged.merge(ato[["month", "avg_sentiment_title", "avg_sentiment_text"]],
                      on="month", how="left", suffixes=('', '_ato'))
merged = merged.merge(aviation21[["month", "avg_sentiment_title", "avg_sentiment_text"]],
                      on="month", how="left", suffixes=('', '_a21'))

# Переименование для удобства
merged = merged.rename(columns={
    "avg_sentiment_title": "lenta_title_sentiment",
    "avg_sentiment_text": "lenta_text_sentiment",
    "avg_sentiment_title_ato": "ato_title_sentiment",
    "avg_sentiment_text_ato": "ato_text_sentiment",
    "avg_sentiment_title_a21": "a21_title_sentiment",
    "avg_sentiment_text_a21": "a21_text_sentiment"
})

merged.to_csv("merged_traffic_and_sentiment-2", index=False)


# Функция для графика
def plot_seasonal(df, metric, ylabel=None):
    if metric not in df.columns:
        print(f"Метрика '{metric}' не найдена.")
        return
    pivot = df.pivot(index="month_name", columns="year", values=metric)
    pivot = pivot.reindex(calendar.month_abbr[1:])  # Убедимся, что все месяцы на месте

    ax = pivot.plot(marker='o')

    plt.title(f"Сезонный график: {metric}")
    plt.xlabel("Месяц")
    plt.ylabel(ylabel or metric)
    plt.xticks(ticks=range(12), labels=calendar.month_abbr[1:], rotation=45)
    plt.grid(True)

    # Легенда сверху слева
    plt.legend(title="Год", loc='upper right', )
    plt.tight_layout()
    plt.show()


# Построение графиков
plot_seasonal(merged, "Passengers_thousands", "Общий пассажиропоток (тыс.)")
plot_seasonal(merged, "Passengers_Domestic", "Внутренний пассажиропоток (тыс.)")
plot_seasonal(merged, "Passengers_International", "Международный пассажиропоток (тыс.)")
plot_seasonal(merged, "lenta_title_sentiment", "Тональность заголовков (Lenta.ru)")
plot_seasonal(merged, "lenta_text_sentiment", "Тональность текстов (Lenta.ru)")
plot_seasonal(merged, "ato_title_sentiment", "Тональность заголовков (ATO.ru)")
plot_seasonal(merged, "ato_text_sentiment", "Тональность текстов (ATO.ru)")
plot_seasonal(merged, "a21_title_sentiment", "Тональность заголовков (aviation21.ru)")
plot_seasonal(merged, "a21_text_sentiment", "Тональность текстов (aviation21.ru)")
