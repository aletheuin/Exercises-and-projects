# Exercises and Projects — Python, Machine Learning, Deep Learning and SQL

A portfolio of notebooks that covers my learning path in data science: classical machine learning with scikit-learn, neural networks built from scratch in NumPy, deep learning with TensorFlow/Keras (computer vision, NLP and time series), SQL analysis, and the two notebooks of my **Master's thesis**: sentiment analysis of Bitcoin tweets and Bitcoin price forecasting with LSTMs.

| Area | What is inside |
|---|---|
| **Master's thesis (TFM)** | Twitter sentiment analysis (TF-IDF + 4 classifiers + LSTM) and Bitcoin price forecasting with a stacked LSTM |
| **Deep learning from scratch** | Logistic regression as a neural network, a shallow network and an L-layer deep network in NumPy |
| **TensorFlow / Keras** | 4 courses with lessons and exercises: CNNs, transfer learning, NLP, sequence models and time series |
| **Machine learning** | Linear and polynomial regression (bias/variance), K-means clustering |
| **Data analysis and SQL** | Exploratory analysis with pandas and seaborn, SQL queries on real datasets |

---

## Table of contents

- [Repository structure](#repository-structure)
- [1. Master's thesis: Bitcoin sentiment and price forecasting](#1-masters-thesis-bitcoin-sentiment-and-price-forecasting)
- [2. Neural networks from scratch (NumPy)](#2-neural-networks-from-scratch-numpy)
- [3. TensorFlow and Keras](#3-tensorflow-and-keras)
- [4. Machine learning projects](#4-machine-learning-projects)
- [5. Data analysis project](#5-data-analysis-project)
- [6. SQL projects](#6-sql-projects)
- [Tech stack](#tech-stack)
- [How to run](#how-to-run)
- [What I would improve today](#what-i-would-improve-today)
- [Credits](#credits)

---

## Repository structure

```text
Exercises-and-projects/
├── TFM/                                            # Master's thesis
│   ├── Analisis de sentimientos.ipynb              # Tweet sentiment: TF-IDF + ML + LSTM
│   └── Prediccion de precios.ipynb                 # Bitcoin price: stacked LSTM
├── Logistic_Regression_with_a_Neural_Network_mindset_v6a.ipynb
├── Planar_data_classification_with_onehidden_layer_v6c.ipynb
├── Building_your_Deep_Neural_Network_Step_by_Step_v8a.ipynb
├── Deep+Neural+Network+-+Application+v8.ipynb
├── TensorFlow/
│   ├── 1. Introduction to TensorFlow/              # Dense nets, callbacks, CNNs, ImageDataGenerator
│   ├── 2. Convolutional Neural Networks in TensorFlow/   # Augmentation, transfer learning, multiclass
│   ├── 3. Natural Language Processing in TensorFlow/     # Tokenisation, embeddings, RNNs, text generation
│   └── 4. Sequences, Time Series and Prediction/         # Forecasting with DNN, RNN, LSTM, Conv1D
│       (each course has lesson notebooks + Exercises/ with question and answer notebooks)
├── proyectos/
│   ├── Problema 1.ipynb                            # Linear vs. polynomial regression (Auto MPG)
│   ├── Problema3.ipynb                             # K-means clustering (US crime data)
│   ├── Analyzing TV data.ipynb                     # Super Bowl TV, ads and halftime shows
│   └── auto.csv · crime_data.csv · super_bowls.csv · tv.csv · halftime_musicians.csv
├── SQL/
│   ├── Analyze International Debt Statistics/      # World Bank debt data
│   └── What and Where Are the World's Oldest Businesses_/
└── README.md
```

---

## 1. Master's thesis: Bitcoin sentiment and price forecasting

**Folder:** `TFM/` · Master's in Big Data and Analytics (IMF Business School and Universidad Nebrija, 2022)

The thesis studies Bitcoin from two angles: **what people say about it** (social media sentiment) and **how its price moves** (time series forecasting).

### 1a. Sentiment analysis of Bitcoin tweets — `Analisis de sentimientos.ipynb`

**Pipeline**

1. **Data collection.** The notebook downloads **6,000 English tweets** for the query *"Bitcoin price"* with the Twitter API (`tweepy`), paginating with `Cursor` and respecting rate limits. They are saved to `tweets.csv`.
2. **Cleaning.** Regular expressions remove mentions, hashtags, retweet markers, URLs and special characters.
3. **Labelling.** Each tweet gets a polarity score with **TextBlob** and is labelled *Negative* (< 0), *Neutral* (= 0) or *Positive* (> 0). Result: 2,800 neutral, 1,782 negative and 1,418 positive tweets.
4. **Exploration.** Polarity distribution and a **word cloud** of the corpus.
5. **Features.** **TF-IDF** (`TfidfVectorizer`) with English stop words from NLTK, `min_df = 7`, `max_df = 0.8`.
6. **Models.** Four classifiers trained on an 80/20 split, plus a deep learning model:

| Model | Test accuracy |
|---|---|
| Random Forest (200 trees) | **0.91** |
| Linear SVM | 0.90 |
| Logistic regression | 0.89 |
| Multinomial Naive Bayes | 0.86 |
| LSTM (Keras: Embedding → LSTM(300) → Dense(128) → Dropout → Softmax) | 0.79 |

Each model is evaluated with a confusion matrix and a per-class precision/recall/F1 report.

**Reading the results.** The labels come from TextBlob, so the classifiers learn to *reproduce TextBlob's lexicon-based labels*. They do not learn human-annotated sentiment. The high accuracy measures how well each model imitates that labeller; a hand-labelled test set would be needed to measure real sentiment accuracy. The TF-IDF models beat the LSTM on 6,000 short texts, which is expected: recurrent networks need more data.

### 1b. Bitcoin price forecasting with LSTM — `Prediccion de precios.ipynb`

**Data.** The **G-Research Crypto Forecasting** dataset (Kaggle): minute-level OHLCV candles for 14 crypto assets. The notebook keeps Bitcoin (`Asset_ID = 1`).

**Pipeline**

1. **Exploration.** Correlation heatmap, skewness and missing values.
2. **Handling gaps.** Missing minutes are *absent rows*, not NaNs. The notebook checks the gaps between timestamps, re-indexes to a regular 60-second grid and forward-fills the close price, so the series has no gaps.
3. **Split and scaling.** A chronological 80/20 split (no shuffling) and `MinMaxScaler`.
4. **Supervised framing.** Sliding windows of **100 minutes** to predict the next close: 323,058 training sequences.
5. **Model.** A **stacked LSTM** (3 × LSTM(50) → Dense(25) → Dense(1)) trained with MSE and Adam for 30 epochs, batch size 512, on a GPU.
6. **Evaluation.** Predicted vs. real prices (scatter and time series, back in dollars with `inverse_transform`) and a comparison of **15-minute log returns** of the predictions and of the real series.

**Reading the results.** The predicted curve follows the real price closely. For one-step-ahead prediction at minute level, the next price is very close to the last one, so the fair benchmark is a **naive (persistence) forecast**, and the return comparison in the notebook is the more demanding test. These are the next steps listed below.

---

## 2. Neural networks from scratch (NumPy)

Four notebooks that build neural networks **without a deep learning framework**, only NumPy, to understand what happens inside `model.fit()`.

| Notebook | What it builds |
|---|---|
| `Logistic_Regression_with_a_Neural_Network_mindset_v6a.ipynb` | Logistic regression as a one-neuron network: sigmoid, cost function, forward and backward propagation, gradient descent. A cat vs. non-cat image classifier, with a study of the learning rate. |
| `Planar_data_classification_with_onehidden_layer_v6c.ipynb` | A network with one hidden layer (tanh) that classifies non-linearly separable 2D data ("flower" dataset). Compared with logistic regression, with tuning of the hidden layer size. |
| `Building_your_Deep_Neural_Network_Step_by_Step_v8a.ipynb` | The building blocks of an **L-layer network**: initialisation, linear and activation forward steps (ReLU, sigmoid), cross-entropy cost, backpropagation and parameter updates. |
| `Deep+Neural+Network+-+Application+v8.ipynb` | Uses those blocks to train a 2-layer and an L-layer network for cat image classification and compares their accuracy. |

---

## 3. TensorFlow and Keras

**Folder:** `TensorFlow/`. Lesson notebooks plus exercises (question and answer versions) from the DeepLearning.AI TensorFlow programme. This work led to the **TensorFlow Developer** certificate (DeepLearning.AI, 2021).

### 3.1 Introduction to TensorFlow

- First neural network: learning a linear relationship with one `Dense` layer (`Hello_World_Layers`, house prices exercise).
- Computer vision with **Fashion-MNIST** and **MNIST**: dense networks, normalisation and **custom callbacks** that stop training at a target accuracy.
- **Convolutions and pooling:** how `Conv2D` + `MaxPooling2D` improve accuracy, and how to visualise the intermediate feature maps.
- Real images with `ImageDataGenerator`: **horses vs. humans** and **happy vs. sad** faces, with binary classification and validation sets.

### 3.2 Convolutional Neural Networks

- **Cats vs. dogs** on real-world images, and the overfitting that appears with small datasets.
- **Data augmentation** (rotation, shifts, shear, zoom, flips) to reduce overfitting.
- **Transfer learning** with a pre-trained **InceptionV3**: freeze the base, add a new head and apply dropout (horses vs. humans).
- **Multiclass classification:** rock-paper-scissors images and **Sign Language MNIST** (24 classes loaded from CSV).

### 3.3 Natural Language Processing

- **Tokenisation and padding** with the Keras `Tokenizer`, handling out-of-vocabulary words.
- **Word embeddings** on the IMDB reviews and News Headlines sarcasm datasets. The trained embeddings are exported (`vecs.tsv`, `meta.tsv`) for the TensorFlow Embedding Projector.
- **Subword tokenisation** (IMDB `subwords8k`).
- Sequence models for text classification: **LSTM, bidirectional LSTM, GRU and Conv1D**, with a comparison of their behaviour.
- **Pre-trained GloVe embeddings** on a sentiment dataset (week 3 exercise).
- **Text generation:** a word-level model trained on Irish song lyrics and on **Shakespeare's sonnets** (week 4 exercise), plus a character-level generation notebook.
- Exercises on the **BBC news** dataset: stop-word removal, tokenisation and topic classification.

### 3.4 Sequences, Time Series and Prediction

- Time series patterns: **trend, seasonality, autocorrelation and noise**, on synthetic series.
- Statistical baselines: **naive forecast, moving average and differencing**, evaluated with MSE and MAE.
- **Windowed datasets** with `tf.data` to frame a forecast as supervised learning.
- Forecasting models: **dense networks, SimpleRNN, (bidirectional) LSTM, Conv1D + LSTM**, with `Lambda` layers for input and output scaling.
- Choosing the learning rate with a **`LearningRateScheduler` sweep**, and the Huber loss.
- Real data: **Sunspots** (monthly) and **daily minimum temperatures** in Melbourne.
- Course notes in PDF (`Notes/`): moving averages, dilated and causal convolutions, RNN input shapes, sequence outputs.

---

## 4. Machine learning projects

**Folder:** `proyectos/`

### Linear vs. polynomial regression — `Problema 1.ipynb`

**Data.** `auto.csv` (Auto MPG): 392 cars with cylinders, displacement, horsepower, weight, acceleration, model year and origin.

**Method.** Continuous variables are standardised with `StandardScaler`, origin is one-hot encoded, and a linear regression is compared with polynomial regressions of degree 2 and 3 (`PolynomialFeatures`), measured by R² on the training and test sets.

**Result.** The degree-3 model reaches R² = 0.59 on training but −0.10 on test: a clear case of **overfitting**. The notebook therefore keeps degree 2, whose training and test scores are similar (0.21 and 0.23).

### K-means clustering — `Problema3.ipynb`

**Data.** `crime_data.csv`: murder, assault and rape rates per 100,000 people and urban population share for the 50 US states.

**Method.** The **elbow method** (within-cluster sum of squares for k = 1…10) suggests **k = 3**. The notebook then fits K-means (`k-means++`), reads the centroids and lists the states in each cluster, from low-crime to high-crime groups.

---

## 5. Data analysis project

### Super Bowl TV, advertising and halftime shows — `proyectos/Analyzing TV data.ipynb`

Exploratory analysis with **pandas, matplotlib and seaborn** of three datasets (`super_bowls.csv`, `tv.csv`, `halftime_musicians.csv`):

- Data quality checks: missing values and outliers in combined points and point differences.
- Do lopsided games ("blowouts") lose viewers?
- How viewership and the **cost of a 30-second ad** have grown over the decades.
- The history of halftime shows: who has the most appearances and who performed the most songs.

---

## 6. SQL projects

Each folder contains the notebook (SQL run against PostgreSQL) and the dataset with its creation script.

| Project | Questions answered |
|---|---|
| **Analyze International Debt Statistics** (World Bank) | Number of distinct countries and debt indicators, total debt, the country with the highest debt, average debt by indicator, the largest principal repayments and the most common indicators. |
| **What and Where Are the World's Oldest Businesses?** | The oldest businesses in the world and on each continent, businesses founded before the year 1000, the most common categories, and category counts by continent with joins and filtered aggregations. |

Techniques used: `SELECT DISTINCT`, aggregates (`SUM`, `AVG`, `COUNT`, `MIN`), `GROUP BY` / `HAVING`, subqueries, multi-table `JOIN`s, `ORDER BY` / `LIMIT`.

---

## Tech stack

- **Language:** Python 3, SQL (PostgreSQL)
- **Data:** pandas, NumPy
- **Machine learning:** scikit-learn (linear and polynomial regression, K-means, Random Forest, SVM, logistic regression, Naive Bayes, TF-IDF)
- **Deep learning:** TensorFlow 2 / Keras (Dense, Conv2D, LSTM, GRU, Bidirectional, Conv1D, Embedding, transfer learning with InceptionV3), NumPy implementations from scratch
- **NLP:** NLTK, TextBlob, Keras `Tokenizer`, GloVe, WordCloud
- **Data collection:** Twitter API (`tweepy`), Kaggle datasets
- **Visualisation:** matplotlib, seaborn
- **Environments:** Jupyter, Google Colab, Kaggle notebooks (GPU)

---

## How to run

```bash
git clone https://github.com/aletheuin/Exercises-and-projects.git
cd Exercises-and-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow nltk textblob wordcloud tweepy jupyter
jupyter notebook
```

Notes per area:

- **TensorFlow notebooks** were written for Google Colab and download their datasets with `wget` or `tensorflow_datasets`. The easiest way to run them is to open them in Colab.
- **Neural networks from scratch** need the helper files of the original assignments (`lr_utils.py`, `planar_utils.py`, `dnn_utils_v2.py`, `testCases_*.py`) and their `.h5` datasets, which are not included in this repository. The saved outputs can be read directly on GitHub.
- **Price forecasting** expects the Kaggle dataset at `/kaggle/input/g-research-crypto-forecasting/`. Run it as a Kaggle notebook with a GPU, or change the path.
- **Sentiment analysis** needs your own Twitter/X API credentials. Load them from environment variables and never commit them.
- **SQL notebooks** expect a PostgreSQL database loaded with the `.sql` / `.csv` files in each `datasets/` folder.

---

## What I would improve today

- **Sentiment:** label a sample of tweets by hand to measure real accuracy, and compare with transformer models (for example a fine-tuned BERT or an LLM used as a zero-shot classifier).
- **Price forecasting:** add a persistence baseline and metrics on returns (RMSE, directional accuracy), validate with walk-forward splits, and join the sentiment scores as an extra feature.
- **K-means:** standardise the variables before clustering, because the assault rate has a much larger scale than the other variables and dominates the distances.
- **Reproducibility:** pin package versions in a `requirements.txt` and move secrets to environment variables.

---

## Credits

- Neural networks from scratch: assignments from *Neural Networks and Deep Learning* (DeepLearning.AI, Coursera).
- TensorFlow notebooks and exercises: DeepLearning.AI TensorFlow programme (Coursera).
- SQL projects and the Super Bowl analysis: guided DataCamp projects.
- Datasets: Kaggle (G-Research Crypto Forecasting), World Bank, UCI Auto MPG, US crime statistics, and the public datasets used in each course.

The Master's thesis notebooks (`TFM/`) and my solutions to the problems in `proyectos/` are my own work.

---

**Author:** Francisco Carlos García Fernández · [GitHub](https://github.com/aletheuin) · [LinkedIn](https://www.linkedin.com/in/fgarciafdz)
