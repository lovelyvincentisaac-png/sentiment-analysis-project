"""Legacy entry point: uses the public fine-tuned SST-2 model, not custom weights."""
from transformers import pipeline

def main():
    classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    while True:
        review = input("Enter review (or quit): ").strip()
        if review.lower() == "quit":
            break
        if not review:
            print("Please enter some text.")
            continue
        result = classifier(review, truncation=True, max_length=512)[0]
        print(f"Sentiment: {result['label']} | Confidence: {result['score']:.2%}")

if __name__ == "__main__":
    main()
