import pandas as pd
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_squared_error
import numpy as np

file_path = "assets/traffic/traffic_2014_2025.xlsx"
df = pd.read_excel(file_path)

# Преобразуем дату и установим индекс
df["date"] = pd.to_datetime(df["date"])
df.set_index("date", inplace=True)

# Берем метрику общего пассажиропотока
ts = df["Passengers_thousands"]

# Делим на train и test
train = ts[:'2019-12-01']
test = ts['2020-01-01':]

model = SARIMAX(train, order=(2, 1, 2), seasonal_order=(1, 1, 1, 12))
# model = ARIMA(train, order=(2, 1, 2))
model_fit = model.fit(disp=False)
forecast = model_fit.forecast(steps=len(test))
forecast.index = test.index

# Подбираем оптимальные параметры модели автоматически
# auto_model = auto_arima(train, seasonal=True, m=12)
#
# forecast = auto_model.predict(n_periods=len(test))
# forecast = pd.Series(forecast, index=test.index)

# Оценим ошибку
rmse = np.sqrt(mean_squared_error(test, forecast))

# Построим график
plt.figure(figsize=(12, 7))
plt.plot(train.index, train, label="Обучающая выборка")
plt.plot(test.index, test, label="Факт")
plt.plot(forecast.index, forecast, label="Прогноз SARIMA", linestyle="--")
plt.title(f"SARIMA-прогноз на 2020–2025 (RMSE = {rmse:.0f})")
plt.xlabel("Дата")
plt.ylabel("Тысяч пассажиров")
plt.legend()

ax = plt.gca()
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

plt.grid(True)
plt.tight_layout()
plt.show()
