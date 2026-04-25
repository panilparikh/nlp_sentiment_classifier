# """
# Exploratory Data Analysis — Sentiment Dataset
# Run this before training to understand your data.
# """

# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from collections import Counter
# import re

# # ─────────────────────────────────────────────
# # LOAD
# # ─────────────────────────────────────────────
# csv_path = "data/reviews.csv"
# if os.path.exists(csv_path):
#     df = pd.read_csv(csv_path)
# else:
#     samples = [
#         ("This product is absolutely amazing!", "positive"),
#         ("Great quality, fast shipping.", "positive"),
#         ("Outstanding performance.", "positive"),
#         ("Love this item, works perfectly.", "positive"),
#         ("Best purchase ever!", "positive"),
#         ("Fantastic, exceeded expectations.", "positive"),
#         ("Good value for money.", "positive"),
#         ("Very happy with this purchase.", "positive"),
#         ("This is terrible. Waste of money.", "negative"),
#         ("Broke after two days.", "negative"),
#         ("Worst product ever bought.", "negative"),
#         ("Poor quality and awful service.", "negative"),
#         ("Totally useless.", "negative"),
#         ("Garbage product. Returned immediately.", "negative"),
#         ("Very bad experience.", "negative"),
#         ("Cheap material, fell apart.", "negative"),
#         ("It is okay, nothing special.", "neutral"),
#         ("Average product, does what it says.", "neutral"),
#         ("Decent quality for the price.", "neutral"),
#         ("Works as expected.", "neutral"),
#         ("Neither great nor terrible.", "neutral"),
#         ("Meets basic requirements.", "neutral"),
#         ("Acceptable, no major complaints.", "neutral"),
#         ("Standard item, on time delivery.", "neutral"),
#     ]
#     df = pd.DataFrame(samples, columns=["text", "label"])
#     print("Using built-in sample data.")

# print(f"Dataset shape: {df.shape}")
# print(df.head())

# # ─────────────────────────────────────────────
# # 1. LABEL DISTRIBUTION
# # ─────────────────────────────────────────────
# plt.figure(figsize=(7, 4))
# colors = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
# counts = df["label"].value_counts()
# bars = plt.bar(counts.index, counts.values,
#                color=[colors.get(l, "#999") for l in counts.index], edgecolor="white")
# for bar, val in zip(bars, counts.values):
#     plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
#              str(val), ha="center", fontsize=11, fontweight="bold")
# plt.title("Label Distribution", fontsize=14)
# plt.xlabel("Sentiment")
# plt.ylabel("Count")
# plt.tight_layout()
# plt.savefig("eda_label_distribution.png", dpi=120)
# plt.close()
# print("Saved: eda_label_distribution.png")

# # ─────────────────────────────────────────────
# # 2. TEXT LENGTH DISTRIBUTION
# # ─────────────────────────────────────────────
# df["text_len"] = df["text"].apply(lambda x: len(str(x).split()))

# plt.figure(figsize=(9, 4))
# for label, color in colors.items():
#     subset = df[df["label"] == label]["text_len"]
#     if len(subset):
#         sns.kdeplot(subset, label=label, color=color, fill=True, alpha=0.3)
# plt.title("Word Count Distribution by Sentiment", fontsize=14)
# plt.xlabel("Word Count")
# plt.ylabel("Density")
# plt.legend()
# plt.tight_layout()
# plt.savefig("eda_text_length.png", dpi=120)
# plt.close()
# print("Saved: eda_text_length.png")

# # ─────────────────────────────────────────────
# # 3. TOP WORDS PER CLASS
# # ─────────────────────────────────────────────
# STOPWORDS = {"the", "a", "an", "is", "it", "this", "and", "of", "to",
#              "for", "in", "with", "my", "i", "was", "very", "so"}

# def top_words(texts, n=10):
#     words = []
#     for t in texts:
#         words.extend(re.findall(r'\b[a-z]+\b', str(t).lower()))
#     return Counter(w for w in words if w not in STOPWORDS).most_common(n)

# fig, axes = plt.subplots(1, 3, figsize=(15, 4))
# for ax, (label, color) in zip(axes, colors.items()):
#     subset = df[df["label"] == label]["text"]
#     words, freqs = zip(*top_words(subset)) if len(subset) else ([], [])
#     ax.barh(list(words)[::-1], list(freqs)[::-1], color=color)
#     ax.set_title(f"Top Words — {label.capitalize()}", fontsize=12)
#     ax.set_xlabel("Frequency")
# plt.tight_layout()
# plt.savefig("eda_top_words.png", dpi=120)
# plt.close()
# print("Saved: eda_top_words.png")

# # ─────────────────────────────────────────────
# # 4. SUMMARY STATS
# # ─────────────────────────────────────────────
# print("\n--- Summary Statistics ---")
# print(df.groupby("label")["text_len"].describe().round(2))


"""
Exploratory Data Analysis — Amazon Reviews FastText Dataset
Supports: test.ft.txt.bz2 / train.ft.txt.bz2 / plain .txt / reviews.csv
Run: python eda.py
"""

import os
import bz2
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
def load_fasttext_bz2(filepath, max_samples=20000):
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
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            raw_label, text = parts
            label = label_map.get(raw_label.strip())
            if label:
                texts.append(text.strip())
                labels.append(label)
    df = pd.DataFrame({"text": texts, "label": labels})
    print(f"Loaded {len(df):,} records from {filepath}")
    return df

candidates = [
    "test.ft.txt.bz2", "train.ft.txt.bz2",
    "test.ft.txt", "train.ft.txt",
    "data/test.ft.txt.bz2", "data/train.ft.txt.bz2",
]

df = None
for path in candidates:
    if os.path.exists(path):
        df = load_fasttext_bz2(path, max_samples=20000)
        break

if df is None and os.path.exists("data/reviews.csv"):
    df = pd.read_csv("data/reviews.csv")
    print(f"Loaded {len(df):,} records from data/reviews.csv")

if df is None:
    print("No data file found — using built-in samples.")
    samples = [
        ("This product is absolutely amazing!", "positive"),
        ("Great quality, fast shipping.", "positive"),
        ("This is terrible. Waste of money.", "negative"),
        ("Broke after two days.", "negative"),
        ("Poor quality and awful service.", "negative"),
        ("Garbage product. Returned immediately.", "negative"),
    ]
    df = pd.DataFrame(samples, columns=["text", "label"])

print(f"\nDataset shape: {df.shape}")
print(df.head(3))

# ─────────────────────────────────────────────
# 1. LABEL DISTRIBUTION
# ─────────────────────────────────────────────
colors = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
counts = df["label"].value_counts()

plt.figure(figsize=(7, 4))
bars = plt.bar(counts.index, counts.values,
               color=[colors.get(l, "#999") for l in counts.index], edgecolor="white")
for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
             f"{val:,}", ha="center", fontsize=11, fontweight="bold")
plt.title("Label Distribution", fontsize=14)
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_label_distribution.png", dpi=120)
plt.close()
print("Saved: eda_label_distribution.png")

# ─────────────────────────────────────────────
# 2. TEXT LENGTH DISTRIBUTION
# ─────────────────────────────────────────────
df["text_len"] = df["text"].apply(lambda x: len(str(x).split()))

plt.figure(figsize=(9, 4))
for label, color in colors.items():
    subset = df[df["label"] == label]["text_len"]
    if len(subset):
        sns.kdeplot(subset, label=label, color=color, fill=True, alpha=0.3)
plt.title("Word Count Distribution by Sentiment", fontsize=14)
plt.xlabel("Word Count")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig("eda_text_length.png", dpi=120)
plt.close()
print("Saved: eda_text_length.png")

# ─────────────────────────────────────────────
# 3. TOP WORDS PER CLASS
# ─────────────────────────────────────────────
STOPWORDS = {"the","a","an","is","it","this","and","of","to","for","in",
             "with","my","i","was","very","so","have","had","are","be",
             "not","but","they","product","item","one","get","got","use"}

def top_words(texts, n=10):
    words = []
    for t in texts:
        words.extend(re.findall(r'\b[a-z]+\b', str(t).lower()))
    return Counter(w for w in words if w not in STOPWORDS).most_common(n)

present_labels = [l for l in colors if l in df["label"].unique()]
fig, axes = plt.subplots(1, len(present_labels), figsize=(7 * len(present_labels), 4))
if len(present_labels) == 1:
    axes = [axes]
for ax, label in zip(axes, present_labels):
    color  = colors[label]
    subset = df[df["label"] == label]["text"]
    result = top_words(subset)
    if result:
        words, freqs = zip(*result)
        ax.barh(list(words)[::-1], list(freqs)[::-1], color=color)
    ax.set_title(f"Top Words — {label.capitalize()}", fontsize=12)
    ax.set_xlabel("Frequency")
plt.tight_layout()
plt.savefig("eda_top_words.png", dpi=120)
plt.close()
print("Saved: eda_top_words.png")

# ─────────────────────────────────────────────
# 4. REVIEW LENGTH BOXPLOT
# ─────────────────────────────────────────────
plt.figure(figsize=(7, 4))
df.boxplot(column="text_len", by="label",
           patch_artist=True,
           boxprops=dict(facecolor="#AED6F1"),
           medianprops=dict(color="red", linewidth=2))
plt.title("Review Length by Sentiment")
plt.suptitle("")
plt.xlabel("Sentiment")
plt.ylabel("Word Count")
plt.tight_layout()
plt.savefig("eda_boxplot.png", dpi=120)
plt.close()
print("Saved: eda_boxplot.png")

# ─────────────────────────────────────────────
# 5. SUMMARY STATS
# ─────────────────────────────────────────────
print("\n--- Summary Statistics (word count) ---")
print(df.groupby("label")["text_len"].describe().round(2))