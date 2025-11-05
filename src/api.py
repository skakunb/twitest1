from fastapi import FastAPI
from pydantic import BaseModel
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import torch

app = FastAPI(title="Twitter Sentiment API")

class MessageIn(BaseModel):
    text: str

class MessagesBatch(BaseModel):
    texts: list[str]

tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
model = RobertaForSequenceClassification.from_pretrained('models/roberta_sentiment')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

def predict_one(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.nn.functional.softmax(logits, dim=-1)
    label_id = probs.argmax(dim=1).item()
    conf = probs[0][label_id].item()
    labels = ['negative', 'neutral', 'positive']
    return {"label": labels[label_id], "confidence": round(conf, 4)}

@app.post("/predict_one")
async def predict_one_api(item: MessageIn):
    return predict_one(item.text)

@app.post("/predict_batch")
async def predict_batch_api(batch: MessagesBatch):
    return [predict_one(t) for t in batch.texts]
