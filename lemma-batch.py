import pandas as pd
import spacy
from tqdm import tqdm
import glob

nlp = spacy.load("ru_core_news_md", disable=["parser", "ner"])
df = pd.read_parquet("assets/lenta-lemmas/lenta_lemmas.parquet")
batch_size = 10000


# Функция лемматизации батчами
def lemmatize_pipe(texts, desc="Лемматизация"):
    results = []
    for doc in tqdm(nlp.pipe(texts, batch_size=1000), total=len(texts), desc=desc):
        lemmas = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
        results.append(" ".join(lemmas))
    return results


# Обработка по частям с отображением общего прогресса
num_batches = len(df) // batch_size + int(len(df) % batch_size != 0)

for i in tqdm(range(0, len(df), batch_size), total=num_batches, desc="Батчи"):
    batch = df.iloc[i:i + batch_size].copy()
    batch['lemmas_text'] = lemmatize_pipe(batch['text'].tolist(), desc="Текст")
    batch['lemmas_title'] = lemmatize_pipe(batch['title'].tolist(), desc="Заголовки")

    # Промежуточное сохранение
    batch.to_parquet(f"lemmas_batch_{i}.parquet", index=False)
    del batch

# Найдём все файлы, соответствующие шаблону
files = sorted(glob.glob("lemmas_batch_*.parquet"))

# Считаем и объединим все в один DataFrame
dfs = [pd.read_parquet(file) for file in files]
df_full = pd.concat(dfs, ignore_index=True)

# Сохраним объединённый файл
df_full.to_parquet("lenta_lemmas_with_batch.parquet", index=False)
