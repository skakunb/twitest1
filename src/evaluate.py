import os
import torch
import pandas as pd
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score
)
import json

# ---------- paths ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_PATH = os.path.join(BASE_DIR, "data", "processed", "val.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "roberta_sentiment")
REPORT_PATH = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_PATH, exist_ok=True)

# ---------- load model ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()

# ---------- load data ----------
df = pd.read_csv(VAL_PATH)
texts = df["clean_text"].astype(str).tolist()
true_labels = df["label"].astype(int).tolist()
label_names = ["negative", "neutral", "positive"]

# ---------- run inference ----------
preds = []
batch_size = 32
for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]
    enc = tokenizer(batch, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        batch_preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
    preds.extend(batch_preds)

# ---------- compute metrics ----------
acc = accuracy_score(true_labels, preds)
precision, recall, f1, _ = precision_recall_fscore_support(true_labels, preds, average="macro")
report = classification_report(true_labels, preds, target_names=label_names, digits=3)
cm = confusion_matrix(true_labels, preds).tolist()

print("Accuracy:", round(acc, 4))
print("Macro F1:", round(f1, 4))
print("\nDetailed report:\n", report)
print("Confusion matrix:\n", cm)

# ---------- save results ----------
result_dict = {
    "accuracy": acc,
    "macro_f1": f1,
    "macro_precision": precision,
    "macro_recall": recall,
    "confusion_matrix": cm,
    "class_report": report,
}

with open(os.path.join(REPORT_PATH, "eval_metrics.json"), "w") as f:
    json.dump(result_dict, f, indent=2)

print(f"✅ Evaluation metrics saved to {REPORT_PATH}/eval_metrics.json")
