import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("assets/traffic_with_sentiment.csv")

df['month'] = pd.to_datetime(df['month'], format='%Y-%m')
df = df[df['month'] >= '2020-01-01']
df = df.sort_values('month')

# Построение графика
fig, ax1 = plt.subplots(figsize=(14, 6))

# Ось 1 — пассажиры
ax1.set_xlabel("Месяц")
ax1.set_ylabel("Пассажиры (тыс.)", color="tab:blue")
ax1.plot(df['month'], df['Passengers_International'], label="Международные", color="tab:blue", marker='o')
ax1.plot(df['month'], df['Passengers_Domestic'], label="Внутренние", color="tab:green", marker='s')
ax1.tick_params(axis='y', labelcolor="black")
ax1.legend(loc="upper left")

# Ось 2 — тональность
ax2 = ax1.twinx()
# ax2.set_ylabel("Средняя тональность", color="tab:red")
# ax2.plot(df['month'], df['avg_sentiment'], color="tab:red", marker='x', label="Тональность")
ax2.set_ylabel("Негативные новости", color="tab:red")
ax2.plot(df['month'], df['negative_news'], color="tab:red", marker='x', label="Негативные новости")
ax2.tick_params(axis='y', labelcolor="tab:red")

# Оформление
plt.title("Пассажиропоток и количество новостей по месяцам")
fig.autofmt_xdate(rotation=45)
fig.tight_layout()
plt.grid(True)
plt.show()