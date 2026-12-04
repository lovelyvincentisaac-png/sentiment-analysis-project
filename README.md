# Movie Review Sentiment Analyzer

A Natural Language Processing (NLP) application built using Python, Hugging Face Transformers, PyTorch and Streamlit.

The application classifies movie reviews as positive or negative and displays a model confidence score through an interactive web interface.

## Application Preview

![Working sentiment analysis application](application_preview.png)

Screenshot from local testing using the custom fine-tuned model.

## Project Overview

The objective was to develop practical experience with NLP, pretrained language models, sentiment classification and application development.

As part of the wider learning project, I also explored model fine-tuning using a custom dataset of 50 labelled reviews (25 positive and 25 negative). The Streamlit application uses the publicly available DistilBERT model fine-tuned on SST-2 by default. It also supports an optional local custom model.

## Application Features

- Interactive Streamlit interface
- Positive and negative sentiment classification
- Prediction confidence scores and visual progress bar
- Clickable example reviews that populate the input field
- Optional local fine-tuned model selection
- Long-input truncation and prediction error handling
- Empty-input validation
- Model caching to avoid unnecessary reloading

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Streamlit
- Git and GitHub

## How It Works

1. The user enters a movie review.
2. The application passes the text to the Hugging Face sentiment analysis pipeline.
3. The input is tokenised and processed by DistilBERT.
4. The model returns a sentiment label and confidence score.
5. Streamlit displays the result.

## Fine-Tuning Experiment

As part of my wider AI Engineering training, I explored fine-tuning a pretrained language model using a custom dataset of 50 labelled reviews.

The experiment helped me develop an understanding of dataset preparation, tokenisation, attention masks, model training, evaluation and the limitations of small datasets.

The custom model files are excluded from version control. The original training code and dataset are now included in the repository: see [custom fine-tuning notebook](custom_fine_tuning.ipynb) and [50-review training dataset](sentiment_edge_cases_50.csv). The notebook was originally developed in Google Colab; its environment and file paths may need adjustment when rerunning it. If you have a saved compatible model and tokenizer, place them in `fine_tuned_sentiment_model/` beside `app.py` and select the local model in the sidebar. Otherwise, the public SST-2 model remains available.

## Model Limitations

- Binary classification does not provide a neutral category.
- Sarcasm, irony, ambiguity and mixed sentiment can lead to incorrect predictions.
- A high model confidence score does not guarantee a correct prediction.
- The small custom training dataset limits the conclusions that can be drawn about generalisation.

## Key Project Files

```text
sentiment-analysis-project/
├── app.py
├── sentiment-analyzer.py       # Interactive command-line demo
├── sentiment-analyzer-finetuned.py # Legacy public-model demo
├── sentiment_analyser.py       # Evaluation script
├── baseline_evaluation.ipynb
├── custom_fine_tuning.ipynb
├── sentiment_edge_cases_50.csv
├── comparison_results_1000.csv
├── application_preview.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/lovelyvincentisaac-png/sentiment-analysis-project.git
cd sentiment-analysis-project
```

Create and activate a virtual environment (macOS/Linux):

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

Open the local address provided by Streamlit in your browser. An internet connection is needed to download the pretrained model on first use if it is not already cached.

## What I Learned

- Natural Language Processing and transformer-based models
- Sentiment classification and model fine-tuning
- Tokenisation, text processing and model inference
- Interactive application development
- Python dependency management and debugging
- Git and GitHub version control

Building an AI application involves more than generating predictions: understanding model limitations, preparing suitable data and creating an accessible user interface are equally important.

## Evaluation

Run `python sentiment_analyser.py` with the saved custom model present to compare both models on the same 1,000 reviews from `stanfordnlp/imdb` (test split, shuffle seed 42, maximum 512 tokens). The script reports classification metrics and exports per-review predictions. The first run may download the public model and dataset.

The [original baseline evaluation notebook](baseline_evaluation.ipynb) and [exported comparative predictions](comparison_results_1000.csv) are available for inspection.

### Recorded comparative results (4 December 2026)

| Metric | Pretrained | Custom fine-tuned |
|---|---:|---:|
| Accuracy | 88.10% | 86.80% |
| Macro precision | 88.16% | 87.29% |
| Macro recall | 88.05% | 86.66% |
| Macro F1 | 88.08% | 86.72% |
| Correct predictions | 881 | 868 |

Confusion matrices (rows = actual negative/positive; columns = predicted negative/positive):

- Pretrained: `[[461, 51], [68, 420]]`
- Fine-tuned: `[[473, 39], [93, 395]]`

Fine-tuning corrected 12 baseline errors but introduced 25 new errors, reducing accuracy by 1.3 percentage points. Negative recall improved while positive recall declined. The public model remains the default based on this comparison. Small training sample size and distribution shift are possible explanations, not established causes.

Both models also passed manual positive and sarcastic-negative examples but misclassified a positive slang example with high confidence. These exploratory tests do not establish performance on slang generally.

Both model options and the Streamlit prediction workflow were successfully tested locally. The recorded results are from an actual local run, not a claim of improved accuracy after fine-tuning.

## Future Improvements

- Consider a separate independent challenge benchmark if further research is needed.
- Evaluate generalisation using a larger, independently labelled dataset of modern slang and sarcasm.

## Disclaimer

This project was developed for educational and portfolio purposes as part of my AI Engineering training.
