"""Evaluate the public SST-2 model on a reproducible IMDB test subset."""
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline

def main():
    dataset = load_dataset("imdb", split="test").shuffle(seed=42).select(range(1000))
    classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    results = classifier(dataset["text"], batch_size=16, truncation=True, max_length=512)
    labels = {"NEGATIVE": 0, "POSITIVE": 1}
    predictions = [labels[result["label"]] for result in results]
    actual = dataset["label"]
    print(f"Accuracy: {accuracy_score(actual, predictions):.4f}")
    print(classification_report(actual, predictions, labels=[0, 1],
                                target_names=["negative", "positive"], zero_division=0))
    print(confusion_matrix(actual, predictions, labels=[0, 1]))

if __name__ == "__main__":
    main()
