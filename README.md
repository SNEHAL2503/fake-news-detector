# AI Based Fake News Detection System

A machine learning web app that predicts whether a news headline or article is
**likely fake or real**, and shows the prediction confidence. You can also train
your own model from the app.

**Technology:** Python, NumPy, Pandas, Scikit-learn, NLTK, Streamlit

## Features
- Enter a news headline or article
- Text analysis using NLTK + TF-IDF + machine learning
- Prediction: Likely Fake / Likely Real / Uncertain
- Confidence score
- Train your own ML model (compares Logistic Regression, Naive Bayes, Random Forest)

## Dataset
Fake and Real News Dataset (ISOT) from Kaggle:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Download it and put `Fake.csv` and `True.csv` inside the `data/` folder.

## Setup
```bash
pip install -r requirements.txt
pip install streamlit
python train.py                  # trains the models and saves the best one
streamlit run streamlit_app.py   # web app
python app.py                    # command line version
```

## Project structure
```
data/             Fake.csv, True.csv (not included, download from Kaggle)
model/            trained model is saved here
preprocess.py     text cleaning (lowercase, stopwords, stemming, source-tag removal)
train.py          trains and compares models
app.py            command line app
streamlit_app.py  web app
```

## Limitations
- The model learns writing style, it does not verify facts.
- The dataset is mostly US political news, so other topics may be less accurate.
- Always verify important news from trusted sources.

## Screenshots

![Fake news result](fake_result.png)
![Fake news result](fake_result1.png)
![Real news result](real_result.png)
![Real news result](real_result1.png)
