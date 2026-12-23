import pandas as pd
import spacy
from tqdm import tqdm
import re

nlp = spacy.load("ru_core_news_md")


# Очистка текста
def clean_text(text):
    text = text.replace("\u00A0", " ")  # замена неразрывного пробела
    text = text.replace(" ", " ")  # замена неразрывного пробела
    text = re.sub(r"<[^>]+>", " ", text)  # удаление HTML
    text = re.sub(r"[^\w\s]", " ", text)  # пунктуация
    text = re.sub(r"\s+", " ", text).strip()  # лишние пробелы
    return text.lower()


# Токенизация и лемматизация
def lemmatize_spacy(text):
    doc = nlp(text)
    lemmas = [token.lemma_ for token in doc if token.is_alpha and not token.is_stop]
    return " ".join(lemmas)


# Загрузка и обработка CSV
df1 = pd.read_csv("assets/aviation21/novosti-aviacii_news.csv")
df2 = pd.read_csv("assets/aviation21/aviacionnye-proisshestviya_news.csv")

df = pd.concat([df1, df2], ignore_index=True)

df.to_csv("assets/aviation21/news.csv", index=False)

# Обработка
df["title_clean"] = df["title"].astype(str).apply(clean_text)
df["text_clean"] = df["text"].astype(str).apply(clean_text)
df["lemmas_title"] = [lemmatize_spacy(text) for text in tqdm(df["title_clean"], desc="Лемматизация заголовков")]
df["lemmas_text"] = [lemmatize_spacy(text) for text in tqdm(df["text_clean"], desc="Лемматизация текстов")]

# Сохраняем результат
df.to_csv("aviation21_news_lemma.csv", index=False)
