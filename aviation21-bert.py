from pandas import read_csv
from transformers import AutoModelForSequenceClassification, BertTokenizerFast
import pandas as pd
import torch
from tqdm import tqdm

#
# # Загружаем модель и токенизатор
# model_name = "blanchefort/rubert-base-cased-sentiment"
# tokenizer = BertTokenizerFast.from_pretrained(model_name)
# model = AutoModelForSequenceClassification.from_pretrained(model_name)
# model.eval()
#
# id2label = {0: 'NEUTRAL', 1: 'POSITIVE', 2: 'NEGATIVE'}
#
#
# @torch.no_grad()
# def predict_batch(texts, batch_size=32):
#     results = []
#
#     for i in tqdm(range(0, len(texts), batch_size), desc="Анализ тональности"):
#
#         batch_texts = texts[i:i + batch_size]
#
#         # Токенизация
#         inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
#
#         # Инференс
#         outputs = model(**inputs)
#         probs = torch.nn.functional.softmax(outputs.logits, dim=1)
#
#         # Получаем метки и вероятности
#         scores, preds = torch.max(probs, dim=1)
#
#         # Переводим в список словарей
#         for label_id, score in zip(preds.tolist(), scores.tolist()):
#             results.append({
#                 'label': id2label[label_id],
#                 'score': round(score, 4)
#             })
#
#     return results
#
#
# df = pd.read_csv("assets/aviation21/aviation21_news_lemma.csv")
#
# titles = df['lemmas_title'].fillna('').str.slice(0, 512).tolist()
# texts = df['lemmas_text'].fillna('').str.slice(0, 512).tolist()
# results_text = predict_batch(texts, batch_size=32)
# results_title = predict_batch(titles, batch_size=32)
#
# df['sentiment_label_title'] = [r['label'] for r in results_title]
# df['sentiment_score_title'] = [r['score'] for r in results_title]
# df['sentiment_label_text'] = [r['label'] for r in results_text]
# df['sentiment_score_text'] = [r['score'] for r in results_text]
#
# # Преобразуем метку в числовой индекс
# label_map = {'NEGATIVE': -1, 'NEUTRAL': 0, 'POSITIVE': 1}
# df['sentiment_index_text'] = df['sentiment_label_text'].map(label_map)
# df['sentiment_index_title'] = df['sentiment_label_title'].map(label_map)
#
# df = read_csv("assets/aviation21/aviation21_sentiment.csv", parse_dates=['date'])
#
# df['month'] = pd.to_datetime(df['date']).dt.to_period('M')
#
# monthly_stats = df.groupby('month').agg(
#     total_news=('sentiment_label_text', 'count'),
#     avg_sentiment_title=('sentiment_index_title', 'mean'),
#     avg_sentiment_text=('sentiment_index_text', 'mean'),
#     negative_news_title=('sentiment_index_title', lambda x: (x == -1).sum()),
#     negative_news_text=('sentiment_index_text', lambda x: (x == -1).sum()),
#     positive_news_title=('sentiment_index_title', lambda x: (x == 1).sum()),
#     positive_news_text=('sentiment_index_text', lambda x: (x == 1).sum()),
#     neutral_news_title=('sentiment_index_title', lambda x: (x == 0).sum()),
#     neutral_news_text=('sentiment_index_text', lambda x: (x == 0).sum())
# ).reset_index()
#
# monthly_stats['month'] = monthly_stats['month'].astype(str)
#
# monthly_stats = monthly_stats.sort_values("month")
# monthly_stats = monthly_stats[monthly_stats['month'] >= '2020-01-01']
#
# monthly_stats.to_csv("assets/aviation21/aviation21_monthly_sentiment.csv", index=False)

import matplotlib.pyplot as plt

monthly_stats = pd.read_csv('assets/aviation21/aviation21_monthly_sentiment.csv')

plt.figure(figsize=(12, 6))
plt.plot(monthly_stats['month'], monthly_stats['avg_sentiment_title'], label='Тональность заголовков', marker='o')
plt.plot(monthly_stats['month'], monthly_stats['avg_sentiment_text'], label='Тональность текстов', marker='o')

plt.title("Средняя тональность новостей по месяцам с сайта aviation21.ru")
plt.ylabel("Среднее значение тональности")
plt.xlabel('Месяц')
plt.xticks(rotation=90)
plt.grid()
plt.tight_layout()
plt.legend()
plt.savefig("assets/images/plots/sentiment_trend.png")
plt.show()
