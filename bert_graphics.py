import pandas as pd

monthly_stats = pd.read_csv("assets/lenta/news_monthly_text_sentiment.csv")
monthly_stats_title = pd.read_csv("assets/lenta/news_monthly_title_sentiment.csv")

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(monthly_stats['month'], monthly_stats['avg_sentiment_text'], label='Тональность текстов', marker='o')
plt.plot(monthly_stats_title['month'], monthly_stats_title['avg_sentiment'], label='Тональность заголовков', marker='o')
# plt.plot(monthly_stats['month'], monthly_stats['positive_news'], label='Положительные', marker='o')
# plt.plot(monthly_stats['month'], monthly_stats['neutral_news'], label='Нейтральные', marker='o')
# plt.plot(monthly_stats['month'], monthly_stats['negative_news'], label='Негативные', marker='o')

plt.xticks(rotation=90)
plt.xlabel('Месяц')
# plt.ylabel('Количество новостей')
plt.ylabel("Среднее значение тональности")
# plt.title("Количество новостей по тональности по месяцам")
plt.title("Средняя тональность по месяцам")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
