import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# df=df = pd.read_csv("assets/ato/ato_news.csv", parse_dates=["date"])
df=df = pd.read_csv("assets/lenta/lenta_all.csv", parse_dates=["date"])
# df = df = pd.read_csv("assets/aviation21/news.csv", parse_dates=["date"])
# df = df[df['date'] >= '2020-01-01']
# Создаем колонку "год-месяц"
df["year_month"] = df["date"].dt.to_period("M").astype(str)

# Считаем количество новостей по каждому месяцу
monthly_counts = df["year_month"].value_counts().sort_index()

average_news_per_month = monthly_counts.mean()
print(f"Среднее количество новостей в месяц: {average_news_per_month:.2f}")

# Строим гистограмму
plt.figure(figsize=(16, 6))
monthly_counts.plot(kind="bar", width=0.8)
plt.xticks(rotation=90)
plt.title("Количество новостей Lenta.ru по месяцам")
plt.xlabel("Месяц")
plt.ylabel("Количество новостей")
plt.tight_layout()
plt.grid(axis="y")
plt.show()
