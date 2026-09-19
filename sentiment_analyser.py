from transformers import pipeline
from datasets import load_dataset
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the IMDB dataset
print("Loading dataset...")
dataset = load_dataset("imdb", split="test[:1000]")


# Load a pre trained sentiment analysis model
print("Loading...")
classifier = pipeline("sentiment-analysis", 
model="distilbert-base-uncased-finetuned-sst-2-english")


# Function to predict sentiment for evaluation
def predict_sentiment(texts, batch_size=32):
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        results = classifier(batch, truncation=True, max_length=512)
        predictions.extend(results)
    return predictions

    texts = datset["text"]




#Test it with a simple example
text = "This movie was fantastic! I really enjoyed it."
result = classifier(text)

print(f"Text: {text}")
print(f"Sentiment: {result}")