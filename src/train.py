import os, json, torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(BASE_DIR, "config.json")) as f:
    cfg = json.load(f)

# -----------------------------
# 1. Load and tokenize data
# -----------------------------
tokenizer = RobertaTokenizer.from_pretrained(cfg["model_name"])

class TwitterDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.texts = df["clean_text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=cfg["max_length"],
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_path = os.path.join(BASE_DIR, "data", "processed", "train.csv")
val_path = os.path.join(BASE_DIR, "data", "processed", "val.csv")

train_ds = TwitterDataset(train_path)
val_ds = TwitterDataset(val_path)

train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"] * 2)

# -----------------------------
# 2. Model setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RobertaForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=cfg["num_labels"]).to(device)

optimizer = AdamW(model.parameters(), lr=cfg["learning_rate"])

# -----------------------------
# 3. Training loop
# -----------------------------
for epoch in range(cfg["num_train_epochs"]):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} training loss: {total_loss/len(train_loader):.4f}")

    # Validation
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].cpu().numpy())
    precision, recall, f1, _ = precision_recall_fscore_support(trues, preds, average="macro")
    acc = accuracy_score(trues, preds)
    print(f"Validation — Acc: {acc:.3f}, F1: {f1:.3f}, Prec: {precision:.3f}, Rec: {recall:.3f}")

# -----------------------------
# 4. Save model
# -----------------------------
model_dir = os.path.join(BASE_DIR, "models", "roberta_sentiment")
os.makedirs(model_dir, exist_ok=True)
model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)
print(f"✅ Model saved to {model_dir}")
