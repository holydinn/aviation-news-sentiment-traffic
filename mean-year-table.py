# Перезагрузка файлов после сброса состояния
import pandas as pd
import calendar

# Повторно загрузим объединённый файл
merged = pd.read_csv("merged_traffic_and_sentiment")

# # Преобразуем дату в datetime, если нужно
# if merged["date"].dtype == object:
#     merged["date"] = pd.to_datetime(merged["date"])
#
# # Добавим колонку "year", если её нет
# if "year" not in merged.columns:
#     merged["year"] = merged["date"].dt.year
#
# # Группировка по году и расчёт средних значений
# yearly_means = merged.groupby("year").mean(numeric_only=True).round(2)
#
# yearly_means.to_csv("yearly_means.csv", index=True)


# Преобразуем дату, если нужно
if merged["date"].dtype == object:
    merged["date"] = pd.to_datetime(merged["date"])

# Добавим колонку "month" в формате YYYY-MM
merged["month_str"] = merged["date"].dt.to_period("M").astype(str)
merged["month_name"] = merged["date"].dt.strftime("%b")
merged["year"] = merged["date"].dt.year
merged["month_num"] = merged["date"].dt.month

# Группируем: усредненные значения по каждому месяцу в разрезе годов
monthly_yearly_avg = merged.groupby(["month_num", "year"]).mean(numeric_only=True).reset_index()

# Добавим читаемые метки месяцев
monthly_yearly_avg["month_name"] = monthly_yearly_avg["month_num"].apply(lambda x: calendar.month_abbr[x])
monthly_yearly_avg = monthly_yearly_avg.sort_values(["month_num", "year"])

monthly_yearly_avg.to_csv("monthly_yearly_avg.csv", index=False)
