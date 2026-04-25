# """
# NLP Sentiment Classifier
# Fine-tuned BERT model for multi-class sentiment classification
# Classes: Positive, Negative, Neutral
# """

# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, f1_score
# from sklearn.preprocessing import LabelEncoder
# import torch
# from torch.utils.data import Dataset, DataLoader
# from transformers import BertTokenizer, BertForSequenceClassification, AdamW, get_scheduler
# from tqdm import tqdm
# import warnings
# warnings.filterwarnings("ignore")

# # ─────────────────────────────────────────────
# # CONFIG
# # ─────────────────────────────────────────────
# MODEL_NAME    = "bert-base-uncased"
# MAX_LEN       = 128
# BATCH_SIZE    = 16
# EPOCHS        = 3
# LR            = 2e-5
# NUM_LABELS    = 3
# SAVE_PATH     = "saved_model"
# DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# print(f"Using device: {DEVICE}")

# # ─────────────────────────────────────────────
# # 1. LOAD / GENERATE DATA
# # ─────────────────────────────────────────────
# def load_data():
#     """
#     Loads data from 'data/reviews.csv' if present.
#     Falls back to a small built-in sample so the script always runs.
#     Expected CSV columns: text, label  (label = positive/negative/neutral)
#     """
#     csv_path = "data/reviews.csv"
#     if os.path.exists(csv_path):
#         df = pd.read_csv(csv_path)
#         print(f"Loaded {len(df)} records from {csv_path}")
#     else:
#         print("No data/reviews.csv found — using built-in sample data.")
#         samples = [
#             ("This product is absolutely amazing! Highly recommend it.", "positive"),
#             ("Great quality, fast shipping. Very satisfied with my purchase.", "positive"),
#             ("Outstanding performance and excellent build quality.", "positive"),
#             ("Love this item, works exactly as described.", "positive"),
#             ("Best purchase I have made this year!", "positive"),
#             ("Fantastic product, exceeded all my expectations.", "positive"),
#             ("Good value for money, would buy again.", "positive"),
#             ("Impressive quality, very happy with this.", "positive"),
#             ("This is terrible. Complete waste of money.", "negative"),
#             ("Broke after two days. Very disappointed.", "negative"),
#             ("Worst product I have ever bought. Do not recommend.", "negative"),
#             ("Poor quality and awful customer service.", "negative"),
#             ("Totally useless, nothing like the description.", "negative"),
#             ("Garbage product. Returned immediately.", "negative"),
#             ("Very bad experience. Never buying again.", "negative"),
#             ("Cheap material, fell apart quickly.", "negative"),
#             ("It is okay, nothing special about it.", "neutral"),
#             ("Average product, does what it says.", "neutral"),
#             ("Decent quality for the price paid.", "neutral"),
#             ("Works as expected, nothing more nothing less.", "neutral"),
#             ("Neither great nor terrible, just average.", "neutral"),
#             ("Meets basic requirements but lacks polish.", "neutral"),
#             ("Acceptable product, no major complaints.", "neutral"),
#             ("Standard item, delivery was on time.", "neutral"),
#         ]
#         df = pd.DataFrame(samples, columns=["text", "label"])
#     return df


# # ─────────────────────────────────────────────
# # 2. PREPROCESSING
# # ─────────────────────────────────────────────
# def preprocess(df):
#     df = df.dropna(subset=["text", "label"]).copy()
#     df["text"] = df["text"].str.lower().str.strip()

#     le = LabelEncoder()
#     df["label_enc"] = le.fit_transform(df["label"])

#     print("\nLabel distribution:")
#     print(df["label"].value_counts())
#     print(f"\nClasses: {list(le.classes_)}")
#     return df, le


# # ─────────────────────────────────────────────
# # 3. PYTORCH DATASET
# # ─────────────────────────────────────────────
# class ReviewDataset(Dataset):
#     def __init__(self, texts, labels, tokenizer, max_len):
#         self.texts     = texts.tolist()
#         self.labels    = labels.tolist()
#         self.tokenizer = tokenizer
#         self.max_len   = max_len

#     def __len__(self):
#         return len(self.texts)

#     def __getitem__(self, idx):
#         enc = self.tokenizer(
#             self.texts[idx],
#             max_length=self.max_len,
#             padding="max_length",
#             truncation=True,
#             return_tensors="pt",
#         )
#         return {
#             "input_ids":      enc["input_ids"].squeeze(0),
#             "attention_mask": enc["attention_mask"].squeeze(0),
#             "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
#         }


# # ─────────────────────────────────────────────
# # 4. TRAINING LOOP
# # ─────────────────────────────────────────────
# def train_epoch(model, loader, optimizer, scheduler):
#     model.train()
#     total_loss, correct, total = 0, 0, 0
#     for batch in tqdm(loader, desc="Training"):
#         input_ids      = batch["input_ids"].to(DEVICE)
#         attention_mask = batch["attention_mask"].to(DEVICE)
#         labels         = batch["labels"].to(DEVICE)

#         outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
#         loss    = outputs.loss
#         logits  = outputs.logits

#         optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#         optimizer.step()
#         scheduler.step()

#         total_loss += loss.item()
#         preds = torch.argmax(logits, dim=1)
#         correct += (preds == labels).sum().item()
#         total   += labels.size(0)

#     return total_loss / len(loader), correct / total


# # ─────────────────────────────────────────────
# # 5. EVALUATION
# # ─────────────────────────────────────────────
# def evaluate(model, loader):
#     model.eval()
#     total_loss, all_preds, all_labels = 0, [], []
#     with torch.no_grad():
#         for batch in tqdm(loader, desc="Evaluating"):
#             input_ids      = batch["input_ids"].to(DEVICE)
#             attention_mask = batch["attention_mask"].to(DEVICE)
#             labels         = batch["labels"].to(DEVICE)

#             outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
#             total_loss += outputs.loss.item()
#             preds = torch.argmax(outputs.logits, dim=1)
#             all_preds.extend(preds.cpu().numpy())
#             all_labels.extend(labels.cpu().numpy())

#     return total_loss / len(loader), np.array(all_preds), np.array(all_labels)


# # ─────────────────────────────────────────────
# # 6. PLOT HELPERS
# # ─────────────────────────────────────────────
# def plot_confusion_matrix(y_true, y_pred, class_names):
#     cm = confusion_matrix(y_true, y_pred)
#     plt.figure(figsize=(7, 5))
#     sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#                 xticklabels=class_names, yticklabels=class_names)
#     plt.title("Confusion Matrix")
#     plt.ylabel("Actual")
#     plt.xlabel("Predicted")
#     plt.tight_layout()
#     plt.savefig("confusion_matrix.png", dpi=120)
#     plt.close()
#     print("Saved: confusion_matrix.png")


# def plot_training_curve(train_losses, val_losses):
#     plt.figure(figsize=(8, 4))
#     plt.plot(train_losses, label="Train Loss", marker="o")
#     plt.plot(val_losses,   label="Val Loss",   marker="o")
#     plt.title("Training vs Validation Loss")
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig("training_curve.png", dpi=120)
#     plt.close()
#     print("Saved: training_curve.png")


# # ─────────────────────────────────────────────
# # 7. MAIN
# # ─────────────────────────────────────────────
# def main():
#     # Data
#     df, le = preprocess(load_data())
#     X_train, X_test, y_train, y_test = train_test_split(
#         df["text"], df["label_enc"], test_size=0.2, random_state=42, stratify=df["label_enc"]
#     )

#     # Tokenizer & Datasets
#     print(f"\nLoading tokenizer: {MODEL_NAME}")
#     tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

#     train_ds = ReviewDataset(X_train.reset_index(drop=True), y_train.reset_index(drop=True), tokenizer, MAX_LEN)
#     test_ds  = ReviewDataset(X_test.reset_index(drop=True),  y_test.reset_index(drop=True),  tokenizer, MAX_LEN)

#     train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
#     test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

#     # Model
#     print(f"Loading model: {MODEL_NAME}")
#     model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
#     model.to(DEVICE)

#     # Optimizer & Scheduler
#     optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
#     total_steps = len(train_loader) * EPOCHS
#     scheduler = get_scheduler("linear", optimizer=optimizer,
#                                num_warmup_steps=int(0.1 * total_steps),
#                                num_training_steps=total_steps)

#     # Training
#     print(f"\nTraining for {EPOCHS} epochs...\n")
#     train_losses, val_losses = [], []

#     for epoch in range(1, EPOCHS + 1):
#         print(f"\n{'='*50}")
#         print(f"Epoch {epoch}/{EPOCHS}")
#         print(f"{'='*50}")

#         train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler)
#         val_loss, val_preds, val_labels = evaluate(model, test_loader)
#         val_f1 = f1_score(val_labels, val_preds, average="weighted")

#         train_losses.append(train_loss)
#         val_losses.append(val_loss)

#         print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
#         print(f"Val   Loss: {val_loss:.4f} | Val F1:    {val_f1:.4f}")

#     # Final Evaluation
#     print("\n" + "="*50)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*50)
#     _, final_preds, final_labels = evaluate(model, test_loader)
#     print("\nClassification Report:")
#     print(classification_report(final_labels, final_preds, target_names=le.classes_))

#     # Plots
#     plot_confusion_matrix(final_labels, final_preds, le.classes_)
#     plot_training_curve(train_losses, val_losses)

#     # Save model
#     os.makedirs(SAVE_PATH, exist_ok=True)
#     model.save_pretrained(SAVE_PATH)
#     tokenizer.save_pretrained(SAVE_PATH)
#     np.save(f"{SAVE_PATH}/label_classes.npy", le.classes_)
#     print(f"\nModel saved to: {SAVE_PATH}/")


# if __name__ == "__main__":
#     main()


"""
NLP Sentiment Classifier
Fine-tuned BERT model — supports Amazon Reviews FastText .bz2 format
Label format in file: __label__1 (negative), __label__2 (positive)
"""

import os
import bz2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from torch.optim import AdamW
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_NAME  = "bert-base-uncased"
MAX_LEN     = 128
BATCH_SIZE  = 16
EPOCHS      = 3
LR          = 2e-5
NUM_LABELS  = 2          # positive / negative (FastText Amazon dataset)
SAVE_PATH   = "saved_model"
MAX_SAMPLES = 50000      # cap rows to keep training fast; set None to use all

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# 1. LOAD FASTTEXT .BZ2 DATA
# ─────────────────────────────────────────────
def load_fasttext_bz2(filepath: str, max_samples: int = None) -> pd.DataFrame:
    """
    Reads Amazon Reviews FastText format:
        __label__1 <review text>   →  negative
        __label__2 <review text>   →  positive

    Supports both .bz2 compressed and plain .txt files.
    """
    label_map = {"__label__1": "negative", "__label__2": "positive"}
    texts, labels = [], []

    open_fn = bz2.open if filepath.endswith(".bz2") else open

    with open_fn(filepath, "rt", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)           # split on first space only
            if len(parts) != 2:
                continue
            raw_label, text = parts
            label = label_map.get(raw_label.strip())
            if label is None:
                continue
            texts.append(text.strip())
            labels.append(label)

    df = pd.DataFrame({"text": texts, "label": labels})
    print(f"Loaded {len(df):,} records from {filepath}")
    return df


def load_data():
    """
    Priority order:
      1. test.ft.txt.bz2   (your file)
      2. train.ft.txt.bz2
      3. test.ft.txt / train.ft.txt  (uncompressed)
      4. data/reviews.csv  (generic CSV fallback)
      5. Built-in samples  (always works, no files needed)
    """
    candidates = [
        "test.ft.txt.bz2",
        "train.ft.txt.bz2",
        "test.ft.txt",
        "train.ft.txt",
        "data/test.ft.txt.bz2",
        "data/train.ft.txt.bz2",
    ]

    for path in candidates:
        if os.path.exists(path):
            print(f"Found FastText file: {path}")
            return load_fasttext_bz2(path, max_samples=MAX_SAMPLES)

    csv_path = "data/reviews.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df):,} records from {csv_path}")
        return df

    print("No data file found — using built-in sample data.")
    samples = [
        ("This product is absolutely amazing! Highly recommend.", "positive"),
        ("Great quality, fast shipping. Very satisfied.", "positive"),
        ("Outstanding performance and excellent build quality.", "positive"),
        ("Love this item, works exactly as described.", "positive"),
        ("Best purchase I have made this year!", "positive"),
        ("Fantastic product, exceeded all my expectations.", "positive"),
        ("Good value for money, would buy again.", "positive"),
        ("Impressive quality, very happy with this.", "positive"),
        ("This is terrible. Complete waste of money.", "negative"),
        ("Broke after two days. Very disappointed.", "negative"),
        ("Worst product I have ever bought.", "negative"),
        ("Poor quality and awful customer service.", "negative"),
        ("Totally useless, nothing like the description.", "negative"),
        ("Garbage product. Returned immediately.", "negative"),
        ("Very bad experience. Never buying again.", "negative"),
        ("Cheap material, fell apart quickly.", "negative"),
    ]
    return pd.DataFrame(samples, columns=["text", "label"])


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].str.lower().str.strip()

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    print("\nLabel distribution:")
    print(df["label"].value_counts())
    print(f"\nClasses: {list(le.classes_)}")
    return df, le


# ─────────────────────────────────────────────
# 3. PYTORCH DATASET
# ─────────────────────────────────────────────
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts.tolist()
        self.labels    = labels.tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─────────────────────────────────────────────
# 4. TRAINING LOOP
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for batch in tqdm(loader, desc="Training"):
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss    = outputs.loss
        logits  = outputs.logits

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return total_loss / len(loader), correct / total


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), np.array(all_preds), np.array(all_labels)


# ─────────────────────────────────────────────
# 6. PLOT HELPERS
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    plt.close()
    print("Saved: confusion_matrix.png")


def plot_training_curve(train_losses, val_losses):
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss", marker="o")
    plt.plot(val_losses,   label="Val Loss",   marker="o")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=120)
    plt.close()
    print("Saved: training_curve.png")


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
def main():
    # Data
    df, le = preprocess(load_data())
    num_labels = len(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label_enc"],
        test_size=0.2, random_state=42, stratify=df["label_enc"]
    )
    print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

    # Tokenizer & Datasets
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_ds = ReviewDataset(X_train.reset_index(drop=True), y_train.reset_index(drop=True), tokenizer, MAX_LEN)
    test_ds  = ReviewDataset(X_test.reset_index(drop=True),  y_test.reset_index(drop=True),  tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Model
    print(f"Loading model: {MODEL_NAME}  (labels={num_labels})")
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
    model.to(DEVICE)

    # Optimizer & Scheduler
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_scheduler("linear", optimizer=optimizer,
                               num_warmup_steps=int(0.1 * total_steps),
                               num_training_steps=total_steps)

    # Training
    print(f"\nTraining for {EPOCHS} epochs  (batch={BATCH_SIZE}, lr={LR})\n")
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{EPOCHS}")
        print(f"{'='*50}")

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler)
        val_loss, val_preds, val_labels = evaluate(model, test_loader)
        val_f1 = f1_score(val_labels, val_preds, average="weighted")

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f}  |  Val F1:    {val_f1:.4f}")

    # Final Evaluation
    print("\n" + "="*50)
    print("FINAL EVALUATION ON TEST SET")
    print("="*50)
    _, final_preds, final_labels = evaluate(model, test_loader)
    print("\nClassification Report:")
    print(classification_report(final_labels, final_preds, target_names=le.classes_))

    # Plots
    plot_confusion_matrix(final_labels, final_preds, le.classes_)
    plot_training_curve(train_losses, val_losses)

    # Save model + label classes
    os.makedirs(SAVE_PATH, exist_ok=True)
    model.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)
    np.save(f"{SAVE_PATH}/label_classes.npy", le.classes_)
    print(f"\nModel saved to: {SAVE_PATH}/")


if __name__ == "__main__":
    main()