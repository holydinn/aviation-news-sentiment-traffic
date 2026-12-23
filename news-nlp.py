import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# ОБЪЕДИНЕНИЕ
# # путь ко всем файлам
# files = sorted(Path(".").glob("lenta-20*.csv"))
# df_all = pd.concat([pd.read_csv(f, encoding="utf-8") for f in files], ignore_index=True)
#
# df_all.to_csv("lenta_all.csv", index=False, encoding="utf-8")


# ОЧИСТКА
# file_path = "lenta_all.csv"
# df = pd.read_csv(file_path)
#
# # 2. Преобразуем дату в формат datetime
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])
#
# # 3. Удаляем дубликаты по заголовку и тексту
# df = df.drop_duplicates(subset=["title", "text"])
#
# # 4. Удаляем пустые или мусорные строки
# df = df.dropna(subset=["title", "text"])
# df = df[df["text"].str.strip() != ""]
# df = df[df["title"].str.strip() != ""]
#
# # 5. Приводим к нижнему регистру
# df["title"] = df["title"].str.lower()
# df["text"] = df["text"].str.lower()
#
# # 6. Удаляем лишние пробелы
# df["title"] = df["title"].str.strip()
# df["text"] = df["text"].str.strip()

# # 8. Сортируем по дате
# df = df.sort_values("date").reset_index(drop=True)
#
# # 9. Сохраняем результат
#
# print(df["date"].isna().sum())  # должно быть 0
# print(df["date"].min(), df["date"].max())  # диапазон должен быть 2020–2025
#
# print(df.duplicated(subset=["title", "text"]).sum())  # должно быть 0
# print((df["text"].str.strip() == "").sum())  # должно быть 0
#
# df.sample(5)[["date", "title", "text"]]
#
# print(df["topic"].value_counts().head(10))
# print(df["tags"].value_counts().head(10))
#
# df.to_csv("lenta_clean.csv", index=False)
# print(f"Готово! Чистый файл сохранён: lenta_clean.csv")


file_path = "assets/lenta/lenta_clean.csv"
df = pd.read_csv(file_path, parse_dates=["date"])

# Убираем пропуски и лишние пробелы
df["topic"] = df["topic"].fillna("Без рубрики").str.strip()
df["tags"] = df["tags"].fillna("Без тега").str.strip()

# -------------------------------
# 1. Гистограмма по темам (topic)
# -------------------------------
topic_counts = df["topic"].value_counts().head(15)

plt.figure(figsize=(10, 6))
topic_counts.plot(kind="barh")
plt.title("Top 15 категорий")
plt.xlabel("Количество новостей")
plt.ylabel("Категория")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# -------------------------------
# 2. Гистограмма по тегам (tags)
# -------------------------------
tag_counts = df["tags"].value_counts().head(15)

plt.figure(figsize=(10, 6))
tag_counts.plot(kind="barh", color="orange")
plt.title("Top 15 подкатегорий")
plt.xlabel("Количество новостей")
plt.ylabel("Подкатегория (тег)")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# -------------------------------
# 3. Количество новостей по месяцам
# -------------------------------
# monthly_news = df.resample("M", on="date").size()
#
# plt.figure(figsize=(12, 5))
# monthly_news.plot()
# plt.title("Динамика количества новостей по месяцам")
# plt.xlabel("Дата")
# plt.ylabel("Количество")
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# Создаем колонку "год-месяц"
df["year_month"] = df["date"].dt.to_period("M").astype(str)

# Считаем количество новостей по каждому месяцу
monthly_counts = df["year_month"].value_counts().sort_index()

# Строим гистограмму
plt.figure(figsize=(16, 6))
monthly_counts.plot(kind="bar", width=0.8)
plt.xticks(rotation=90)
plt.title("Количество новостей по месяцам")
plt.xlabel("Месяц")
plt.ylabel("Количество новостей")
plt.tight_layout()
plt.grid(axis="y")
plt.show()