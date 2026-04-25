"""
Sentiment Classifier — Gradio Inference App
Run: python app.py
Then open the local URL shown in terminal.
"""

import numpy as np
import torch
import gradio as gr
from transformers import BertTokenizer, BertForSequenceClassification

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "saved_model/sentiment_model"
MAX_LEN    = 128
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print(f"Loading model from: {MODEL_PATH}")
tokenizer     = BertTokenizer.from_pretrained(MODEL_PATH)
model         = BertForSequenceClassification.from_pretrained(MODEL_PATH)
label_classes = np.load(f"{MODEL_PATH}/label_classes.npy", allow_pickle=True)
model.to(DEVICE)
model.eval()
print(f"Model loaded. Classes: {list(label_classes)}")


# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
def predict(text: str):
    if not text.strip():
        return "Please enter some text.", {}

    enc = tokenizer(
        text.lower().strip(),
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    probs      = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx   = int(np.argmax(probs))
    pred_label = label_classes[pred_idx].upper()

    confidence = {label_classes[i]: float(probs[i]) for i in range(len(label_classes))}

    emoji_map = {"positive": "😊 POSITIVE", "negative": "😞 NEGATIVE", "neutral": "😐 NEUTRAL"}
    display   = emoji_map.get(label_classes[pred_idx], pred_label)

    return display, confidence


# ─────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────
examples = [
    ["This product is absolutely amazing! Best purchase ever."],
    ["Terrible quality, broke after one day. Total waste of money."],
    ["It is okay, nothing special but does the job."],
    ["Outstanding performance and great build quality!"],
    ["Average product, delivery was on time."],
]

with gr.Blocks(title="Sentiment Classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎭 NLP Sentiment Classifier
    **Fine-tuned BERT model** for multi-class sentiment analysis.  
    Enter a product review and get instant sentiment prediction with confidence scores.
    """)

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Enter Review Text",
                placeholder="Type a product review here...",
                lines=4
            )
            submit_btn = gr.Button("Analyze Sentiment", variant="primary")

        with gr.Column(scale=1):
            label_output = gr.Label(label="Predicted Sentiment")
            scores_output = gr.Label(label="Confidence Scores")

    gr.Examples(examples=examples, inputs=text_input)

    submit_btn.click(
        fn=predict,
        inputs=text_input,
        outputs=[label_output, scores_output]
    )
    text_input.submit(
        fn=predict,
        inputs=text_input,
        outputs=[label_output, scores_output]
    )

    gr.Markdown("""
    ---
    **Model:** `bert-base-uncased` fine-tuned on product reviews  
    **Classes:** Positive · Negative · Neutral
    """)

if __name__ == "__main__":
    demo.launch(share=False)
