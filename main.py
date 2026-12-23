import pandas as pd


# Путь к Excel-файлу
file_path = "assets/traffic/traffic.xlsx"  # или "путь/к/файлу/traffic.xlsx"

# Загружаем данные с листа
df = pd.read_excel(file_path, sheet_name="Лист1")

# Находим индексы нужных строк
rpk_row = df[df.iloc[:, 0] == '1.'].index[0]
passengers_row = df[df.iloc[:, 0] == '3.'].index[0]
load_factor_row = df[df.iloc[:, 0] == '8.'].index[0]

# Извлекаем заголовки с датами
dates = pd.to_datetime(df.iloc[0, 3:], errors='coerce')

# Основные метрики
rpk = pd.to_numeric(df.iloc[rpk_row, 3:], errors="coerce")
passengers = pd.to_numeric(df.iloc[passengers_row, 3:], errors="coerce")
load_factor = pd.to_numeric(df.iloc[load_factor_row, 3:], errors="coerce")

# International / Domestic
rpk_int = pd.to_numeric(df.iloc[rpk_row + 1, 3:], errors="coerce")
rpk_dom = pd.to_numeric(df.iloc[rpk_row + 2, 3:], errors="coerce")

passengers_int = pd.to_numeric(df.iloc[passengers_row + 1, 3:], errors="coerce")
passengers_dom = pd.to_numeric(df.iloc[passengers_row + 2, 3:], errors="coerce")

load_factor_int = pd.to_numeric(df.iloc[load_factor_row + 1, 3:], errors="coerce")
load_factor_dom = pd.to_numeric(df.iloc[load_factor_row + 2, 3:], errors="coerce")

# Собираем в единый DataFrame
traffic = pd.DataFrame({
    "date": dates.reset_index(drop=True),
    "RPK_million": rpk.reset_index(drop=True),
    "Passengers_thousands": passengers.reset_index(drop=True),
    "Load_Factor": load_factor.reset_index(drop=True),
    "RPK_International": rpk_int.reset_index(drop=True),
    "RPK_Domestic": rpk_dom.reset_index(drop=True),
    "Passengers_International": passengers_int.reset_index(drop=True),
    "Passengers_Domestic": passengers_dom.reset_index(drop=True),
    "LoadFactor_International": load_factor_int.reset_index(drop=True),
    "LoadFactor_Domestic": load_factor_dom.reset_index(drop=True),
})

# Оставляем только данные с 2019 года
traffic = traffic[traffic["date"] >= "2019-01-01"].reset_index(drop=True)

# Вывод таблицы
print(traffic.head())

# Сохраняем итоговый датафрейм в Excel-файл
output_path = "assets/traffic/traffic_2019_2025.xlsx"
traffic.to_excel(output_path, index=False)
