"""Compare public and locally fine-tuned DistilBERT on the same IMDB test sample."""
import argparse
import csv
import gc
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
CUSTOM_MODEL = ROOT / "fine_tuned_sentiment_model"
LABELS = {"NEGATIVE": 0, "POSITIVE": 1}


def evaluate(name, model, texts, actual):
    print(f"\nEvaluating {name} ({len(texts)} reviews)...", flush=True)
    classifier = pipeline("sentiment-analysis", model=str(model), tokenizer=str(model), device=-1)
    predictions, confidence = [], []
    for start in range(0, len(texts), 16):
        results = classifier(texts[start:start + 16], batch_size=8,
                             truncation=True, max_length=512)
        for result in results:
            label = result["label"].upper()
            if label not in LABELS:
                raise ValueError(f"Unexpected model label: {label}. Check config.json.")
            predictions.append(LABELS[label])
            confidence.append(float(result["score"]))
        if len(predictions) % 160 == 0 or len(predictions) == len(texts):
            print(f"Processed {len(predictions)}/{len(texts)}", flush=True)
    print(f"Accuracy: {accuracy_score(actual, predictions):.2%}")
    print(classification_report(actual, predictions, labels=[0, 1],
                                target_names=["negative", "positive"], digits=4, zero_division=0))
    print("Confusion matrix (actual rows, predicted columns):")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))
    del classifier
    gc.collect()
    return predictions, confidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.samples <= 25000:
        parser.error("--samples must be between 1 and 25000")
    if not (CUSTOM_MODEL / "config.json").is_file():
        raise SystemExit("Local fine-tuned model not found. Restore fine_tuned_sentiment_model/ first.")
    print(f"PyTorch: {torch.__version__}; CPU evaluation", flush=True)
    dataset = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=42).select(range(args.samples))
    texts, actual = list(dataset["text"]), list(dataset["label"])
    print(f"Sample: {len(actual)} reviews; negative={actual.count(0)}, positive={actual.count(1)}")
    base, base_conf = evaluate("Pretrained DistilBERT", BASE_MODEL, texts, actual)
    custom, custom_conf = evaluate("Local fine-tuned model", CUSTOM_MODEL, texts, actual)
    print("\nCOMPARISON")
    print(f"Pretrained accuracy: {accuracy_score(actual, base):.2%}")
    print(f"Fine-tuned accuracy: {accuracy_score(actual, custom):.2%}")
    print(f"Baseline errors corrected: {sum(b != a and c == a for a, b, c in zip(actual, base, custom))}")
    print(f"New errors introduced: {sum(b == a and c != a for a, b, c in zip(actual, base, custom))}")
    output = ROOT / f"comparison_results_{args.samples}.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "actual", "pretrained_prediction", "pretrained_confidence", "custom_prediction", "custom_confidence"])
        for i, (a, b, bc, c, cc) in enumerate(zip(actual, base, base_conf, custom, custom_conf)):
            writer.writerow([i, a, b, bc, c, cc])
    print(f"Saved per-review predictions: {output}")


if __name__ == "__main__":
    main()
