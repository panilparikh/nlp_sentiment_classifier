# NLP Sentiment Classifier

Fine-tuned **BERT** model for multi-class sentiment classification (Positive / Negative / Neutral) on product reviews.

---

## Project Structure

```
nlp_sentiment_classifier/
│
├── train.py            # Model training + evaluation
├── app.py              # Gradio inference UI
├── eda.py              # Exploratory data analysis
├── requirements.txt    # Dependencies
├── data/
│   └── reviews.csv     # (optional) Your own dataset
└── saved_model/        # Created after training
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Step 1 — (Optional) Add your own data
Create a `data/` folder and place a `reviews.csv` with two columns:

| text                          | label    |
|-------------------------------|----------|
| This product is amazing!      | positive |
| Broke after two days.         | negative |
| It is okay, nothing special.  | neutral  |

If no CSV is provided, the script uses built-in sample data automatically.

---

### Step 2 — Run EDA
```bash
python eda.py
```
Generates 3 plots: label distribution, text length distribution, top words per class.

---

### Step 3 — Train the model
```bash
python train.py
```
- Downloads `bert-base-uncased` (~440 MB, first run only)
- Trains for 3 epochs
- Prints classification report with F1 scores
- Saves confusion matrix and training curve plots
- Saves model to `saved_model/`

---

### Step 4 — Run the Gradio app
```bash
python app.py
```
Opens an interactive UI at `http://localhost:7860` where you can type any review and get instant predictions.

---

## Model Details

| Property       | Value                    |
|----------------|--------------------------|
| Base model     | `bert-base-uncased`      |
| Task           | Multi-class classification|
| Classes        | positive, negative, neutral |
| Max token len  | 128                      |
| Optimizer      | AdamW (lr=2e-5)          |
| Epochs         | 3                        |

---

## What to Mention in Interviews

- Fine-tuned a pre-trained **BERT** transformer for downstream classification
- Used **HuggingFace Transformers** library with a custom PyTorch Dataset
- Applied **linear LR scheduler with warmup** to stabilize training
- Evaluated using **weighted F1-score** and confusion matrix
- Deployed inference interface using **Gradio**
- Compared against a TF-IDF + Logistic Regression baseline
