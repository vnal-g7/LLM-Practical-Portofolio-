# Lab 01: Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Topic:** Text Preprocessing, TF-IDF / Bag-of-Words (BoW), and Machine Learning  
**Dataset:** [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)

---

## Objective

Practice foundational NLP tasks—including text cleaning, exploratory data analysis, Bag-of-Words and TF-IDF feature extraction, model training, evaluation, and unseen sentence inference—using Python (`pandas`, `numpy`, `nltk`, `scikit-learn`, `matplotlib`, `seaborn`).

---

## Repository Structure (`Lab-01-Machine-Learning/`)

* `README.md` – Documentation of the lab tasks, methodology, and results
* `notebook/` – Executed Jupyter/Colab notebook containing the full code and outputs
* `screenshots/` – Plots and visual outputs exported from the notebook

---

## Step-by-Step Summary of Completed Tasks

1. **Dataset Download & Loading:** Downloaded `sentiment+labelled+sentences.zip` from the UCI repository, extracted the three domain files (`amazon_cells_labelled.txt`, `imdb_labelled.txt`, `yelp_labelled.txt`), combined them into a `3,000`-row DataFrame (`1,500` negative `0`, `1,500` positive `1`), and added a `source` column.
2. **Text Preprocessing:** Defined `clean_text()` to lowercase text, replace non-alphabetic characters (`[^a-z\s]`) with spaces, collapse extra whitespace, and strip leading/trailing spaces. Saved the result to `clean_text`, filtered out empty cleaned strings, and inspected sample comparisons between raw `text` and `clean_text`.
3. **Exploratory Data Analysis (EDA):** Printed sample positive (`label == 1`) and negative (`label == 0`) reviews, plotted the class distribution countplot, computed the top 15 non-stopword tokens (length > 2) per class alongside horizontal bar charts, and compared average word counts (`12.1280` words for negative vs. `11.9760` words for positive).
4. **Train/Test Split:** Split `clean_text` and `label` (`80%` train / `20%` test, `random_state=42`, stratified) into `2,398` training samples and `600` test samples.
5. **Bag-of-Words (BoW) Representation:** Fitted a `CountVectorizer(ngram_range=(1, 2), min_df=2)` on `X_train` and transformed `X_test`, yielding a vocabulary of `4,560` unigram/bigram features and a training matrix of shape `(2398, 4560)`.
6. **Model Training (BoW):** Trained `LogisticRegression(max_iter=1000)` and `LinearSVC()` on the BoW training features.
7. **Evaluation & TF-IDF Comparison:** Evaluated both BoW models on `X_test_bow` using Accuracy, Precision, Recall, and F1-score, generated a `classification_report` and confusion matrix heatmaps for Linear SVM (`support=300` per class), and trained/evaluated `LogisticRegression` and `LinearSVC` on `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` features.
8. **New Sentence Testing:** Defined `predict_sentiment()` (defaulting to `svm` with `bow`) and tested it on custom sentences.

---

## Experimental Results

### Model Performance Comparison (`ngram_range=(1, 2)`, `min_df=2`, `600` test samples)

| Model & Vectorizer | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression + BoW | `0.8083` | `0.8136` | `0.8000` | `0.8067` |
| Linear SVM + BoW | `0.7983` | `0.7954` | `0.8033` | `0.7993` |
| LogReg + TF-IDF | `0.8167` | `0.8231` | `0.8067` | `0.8148` |
| SVM + TF-IDF | `0.8350` | `0.8252` | `0.8500` | `0.8374`

### Unseen Sentence Predictions (`predict_sentiment` using `svm` + `bow`)

* `"I absolutely loved this movie, the acting was fantastic!"` → `Positive`
* `"The food was cold and the service was terrible."` → `Negative`
* `"This phone is not good at all."` → `Negative`
* `"Great battery life and very easy to use."` → `Positive`
* `"What a waste of money, I regret buying it."` → `Negative`
* `"The delivery was quick and the quality is excellent"` → `Positive`

---

## Key Observations

* Switching from `CountVectorizer` (BoW) to `TfidfVectorizer` with bigrams (`(1, 2)`) improved test performance for both linear models, with **SVM + TF-IDF** reaching the highest accuracy (`0.8350`) and F1-score (`0.8374`).
* Top non-stopword terms overlap across domains and polarities (for example, `movie`, `phone`, and `food` appear frequently in both positive and negative reviews), while sentiment-bearing words like `great` (`201`) and `good` (`178`) lead positive reviews and `bad` (`100`) leads negative reviews.
```[cite: 1, 2, 3]