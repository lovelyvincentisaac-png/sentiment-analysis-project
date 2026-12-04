# Movie Review Sentiment Analyzer

A Natural Language Processing (NLP) application built using Python, Hugging Face Transformers, PyTorch and Streamlit.

The application classifies movie reviews as positive or negative and displays a model confidence score through an interactive web interface.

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

The custom model files are excluded from version control. The original fine-tuning experiment is not currently reproducible from the published application alone. If you have a saved compatible model and tokenizer, place them in `fine_tuned_sentiment_model/` beside `app.py` and select the local model in the sidebar. Otherwise, the public SST-2 model remains available.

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

Run `python sentiment_analyser.py` to evaluate the public SST-2 model on a seeded sample of 1,000 IMDB test reviews. The script prints accuracy, precision, recall, F1 and a confusion matrix. The first run downloads the dataset and model. No evaluation results are claimed here until the script has been run.

## Future Improvements

- Recover the original custom training dataset and fine-tuning code.
- Evaluate the custom model on independent test data.
- Add a screenshot of the running application.

## Disclaimer

This project was developed for educational and portfolio purposes as part of my AI Engineering training.
