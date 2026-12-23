import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

file_path = "assets/traffic/traffic_2014_2025.xlsx"  # или "путь/к/файлу/traffic.xlsx"
traffic_df = pd.read_excel(file_path)

# traffic_df = pd.read_csv('merged_traffic_and_sentiment-with_avg.csv')

# Преобразуем колонку даты в формат datetime
traffic_df["date"] = pd.to_datetime(traffic_df["date"])
traffic_df["Passengers_thousands_diff"] = traffic_df["Passengers_thousands"].diff(12)
traffic_df["Passengers_International_diff"] = traffic_df["Passengers_International"].diff(12)
traffic_df["Passengers_Domestic_diff"] = traffic_df["Passengers_Domestic"].diff(12)

# Установим стиль
plt.style.use("seaborn-v0_8-whitegrid")


# Построим графики по ключевым показателям
def plot_metric(metric, ylabel, title):
    plt.figure(figsize=(12, 7))
    plt.plot(traffic_df["date"], traffic_df[metric], marker='o')
    plt.title(title)
    plt.xlabel("Дата")
    plt.ylabel(ylabel)
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.tight_layout()
    plt.show()


# График общего пассажиропотока (в тысячах)
# plot_metric("Passengers_thousands", "Тысяч пассажиров", "Общий пассажиропоток Аэрофлота (2019–2025)")

# Международные и внутренние пассажиры
plt.figure(figsize=(12, 7))
plt.plot(traffic_df["date"], traffic_df["Passengers_thousands_diff"], label="Общий", marker='o')
plt.plot(traffic_df["date"], traffic_df["Passengers_International_diff"], label="Международный", marker='o')
plt.plot(traffic_df["date"], traffic_df["Passengers_Domestic_diff"], label="Внутренний", marker='o')
plt.title("Дифференцированный пассажиропоток ")
plt.xlabel("Дата")
plt.ylabel("Тысяч пассажиров")
plt.legend()
ax = plt.gca()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
plt.show()
#
# # Фактор загрузки
# plot_metric("Load_Factor", "Процент", "Коэффициент занятости пассажирских кресел")
#
# # Загрузка по направлениям
# plt.figure(figsize=(12, 7))
# plt.plot(traffic_df["date"], traffic_df["LoadFactor_International"], label="Международный", marker='o')
# plt.plot(traffic_df["date"], traffic_df["LoadFactor_Domestic"], label="Внутренний", marker='o')
# plt.title("Коэффициент занятости пассажирских кресел по направлениям")
# plt.xlabel("Дата")
# plt.ylabel("Процент")
# plt.legend()
# ax = plt.gca()
# ax.xaxis.set_major_locator(mdates.YearLocator())
# ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
# plt.tight_layout()
# plt.show()
#
#
# # Фактор загрузки
# plot_metric("RPK_million", "Пассажиро-километр", "Выполненный пассажирооборот")
#
# # Загрузка по направлениям
# plt.figure(figsize=(12, 7))
# plt.plot(traffic_df["date"], traffic_df["RPK_International"], label="Международный", marker='o')
# plt.plot(traffic_df["date"], traffic_df["RPK_Domestic"], label="Внутренний", marker='o')
# plt.title("Выполненный пассажирооборот по направлениям")
# plt.xlabel("Дата")
# plt.ylabel("Пассажиро-километр")
# plt.legend()
# ax = plt.gca()
# ax.xaxis.set_major_locator(mdates.YearLocator())
# ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
# plt.tight_layout()
# plt.show()
