from transformers import AutoModelForSequenceClassification, BertTokenizerFast
import pandas as pd
import torch
from tqdm import tqdm

# Загружаем модель и токенизатор
model_name = "blanchefort/rubert-base-cased-sentiment"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

id2label = {0: 'NEUTRAL', 1: 'POSITIVE', 2: 'NEGATIVE'}


@torch.no_grad()
def predict_batch(texts, batch_size=32, save_every=10000, save_prefix="text_sentiment"):
    results = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Анализ тональности"):

        batch_texts = texts[i:i + batch_size]

        # Токенизация
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors='pt')

        # Инференс
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)

        # Получаем метки и вероятности
        scores, preds = torch.max(probs, dim=1)

        # Переводим в список словарей
        for label_id, score in zip(preds.tolist(), scores.tolist()):
            results.append({
                'label': id2label[label_id],
                'score': round(score, 4)
            })

        # Промежуточное сохранение каждые N текстов
        if (i + batch_size) % save_every == 0 or (i + batch_size) >= len(texts):
            temp_df = pd.DataFrame(results)
            temp_df.to_csv(f"{save_prefix}_{i + batch_size}.csv", index=False)

    return results


df = pd.read_parquet("assets/lenta-lemmas/lenta_lemmas_text.parquet")

texts = df['lemmas_text'].fillna('').str.slice(0, 512).tolist()
results = predict_batch(texts, batch_size=32)

df['sentiment_label_text'] = [r['label'] for r in results]
df['sentiment_score_text'] = [r['score'] for r in results]

# Преобразуем метку в числовой индекс
label_map = {'NEGATIVE': -1, 'NEUTRAL': 0, 'POSITIVE': 1}
df['sentiment_index_text'] = df['sentiment_label_text'].map(label_map)

df.to_csv("lenta_text_sentiment.csv", index=False)

# df = pd.read_parquet("lenta_title_sentiment.parquet")

df['month'] = pd.to_datetime(df['date']).dt.to_period('M')

monthly_stats = df.groupby('month').agg(
    total_news_text=('sentiment_label_text', 'count'),
    avg_sentiment_text=('sentiment_index_text', 'mean'),
    negative_news_text=('sentiment_index_text', lambda x: (x == -1).sum()),
    positive_news_text=('sentiment_index_text', lambda x: (x == 1).sum()),
    neutral_news_text=('sentiment_index_text', lambda x: (x == 0).sum())
).reset_index()

monthly_stats['month'] = monthly_stats['month'].astype(str)

monthly_stats.to_csv("news_monthly_text_sentiment.csv", index=False)

# traffic = pd.read_excel("traffic_2019_2025.xlsx")
# traffic['month'] = pd.to_datetime(traffic['date'], dayfirst=True).dt.to_period('M').astype(str)
#
# # Объединение по месяцу
# merged = pd.merge(traffic, monthly_stats, on="month", how="left")
#
# # Сохрани для модели или визуализации
# merged.to_csv("traffic_with_sentiment.csv", index=False)
