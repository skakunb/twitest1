import os
import pandas as pd
from sklearn.model_selection import train_test_split
import re

# --- Resolve project root robustly ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "train.csv")
SAVE_DIR = os.path.join(BASE_DIR, "data", "processed")

def infer_and_load_csv(path):
    """Try reading CSV with header; if columns look like data, read without header and assign names."""
    # Try reading with header=0 first
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = [c.strip() for c in df.columns.tolist()]

    # If we see expected column names, return
    lower_cols = [c.lower() for c in cols]
    if ("sentiment" in lower_cols) or ("label" in lower_cols) or ("text" in lower_cols) or ("content" in lower_cols):
        return df

    # Otherwise assume file has no header: read with header=None and assign expected names
    df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    # Heuristic: if 4 columns -> [id, entity, sentiment, text]
    if df.shape[1] == 4:
        df.columns = ["id", "entity", "sentiment", "text"]
    elif df.shape[1] == 3:
        # [id, sentiment, text] or [entity, sentiment, text] -> try a safe default
        df.columns = ["id", "sentiment", "text"]
    else:
        # fallback: give generic names
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    return df

def clean_text_series(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    # remove urls and @mentions, strip extra spaces
    s = s.str.replace(r"http\S+", "", regex=True)
    s = s.str.replace(r"@\w+", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s

def preprocess_data():
    os.makedirs(SAVE_DIR, exist_ok=True)
    df = infer_and_load_csv(RAW_PATH)

    # detect text column: prefer names 'text', 'content', otherwise choose the last column
    candidate_text_cols = [c for c in df.columns if c.lower() in ("text", "content", "tweet", "sentence")]
    if candidate_text_cols:
        text_col = candidate_text_cols[0]
    else:
        # fallback: choose the last column (common pattern: id, entity, sentiment, text)
        text_col = df.columns[-1]

    # detect sentiment column
    candidate_sent_cols = [c for c in df.columns if c.lower() in ("sentiment", "label", "sent")]
    if candidate_sent_cols:
        sent_col = candidate_sent_cols[0]
    else:
        # fallback: try second or third column
        sent_col = df.columns[2] if len(df.columns) > 2 else df.columns[1]

    # Standardize sentiment values to lowercase
    df[sent_col] = df[sent_col].astype(str).str.strip().str.lower()

    # Map common variants to our 3 classes
    def normalize_sent(x):
        x = x.lower()
        if x.startswith("neg"):
            return "negative"
        if x.startswith("pos"):
            return "positive"
        if x.startswith("neu"):
            return "neutral"
        # some datasets use 0/1/2
        if x in ("0", "1", "2"):
            # heuristic: 0->negative,1->neutral,2->positive
            mapping = {"0": "negative", "1": "neutral", "2": "positive"}
            return mapping[x]
        # fallback: if numeric but outside, treat as neutral
        if re.fullmatch(r"\\d+", x):
            return "neutral"
        # fallback generic
        return x

    df["sentiment_norm"] = df[sent_col].apply(normalize_sent)

    # Clean text
    df["clean_text"] = clean_text_series(df[text_col])

    # Drop rows where sentiment or text is missing/empty
    df = df[df["clean_text"].str.strip() != ""]
    df = df[df["sentiment_norm"].str.strip() != ""]

    # Map to labels
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    df["label"] = df["sentiment_norm"].map(label_map)

    # drop rows where mapping failed
    df = df[df["label"].notnull()]

    # stratified split
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42, stratify=df["label"])

    train_df[["clean_text", "sentiment_norm", "label"]].to_csv(os.path.join(SAVE_DIR, "train.csv"), index=False)
    val_df[["clean_text", "sentiment_norm", "label"]].to_csv(os.path.join(SAVE_DIR, "val.csv"), index=False)

    print(f"✅ Data preprocessed and saved to: {SAVE_DIR}")
    print(f"Samples -> train: {len(train_df)}, val: {len(val_df)}")
    print("Columns used:", "text_col=", text_col, "sent_col=", sent_col)

if __name__ == "__main__":
    preprocess_data()
