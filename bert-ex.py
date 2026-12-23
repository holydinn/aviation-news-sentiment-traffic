from transformers import AutoModelForSequenceClassification, BertTokenizerFast, AutoTokenizer
import torch

model = AutoModelForSequenceClassification.from_pretrained("blanchefort/rubert-base-cased-sentiment")
tokenizer = AutoTokenizer.from_pretrained("blanchefort/rubert-base-cased-sentiment")

text = "память сергей тресвятского реквием сломанным крыльям"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    predicted_class = torch.argmax(probs, dim=1).item()
    print(predicted_class)
