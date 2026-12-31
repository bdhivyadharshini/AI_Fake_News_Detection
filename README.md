AI-Powered Fake News Detection System

An AI-powered web application that uses Machine Learning to classify news articles as REAL NEWS or FAKE NEWS.

1. Project Overview

This project uses two Machine Learning models to detect potentially fake news articles.

Features

- News classification
- Logistic Regression prediction
- SGD model prediction
- Model comparison
- Prediction history
- Dashboard analytics
- Manual fact-checking resources

2. Technologies Used

Frontend

- HTML
- CSS
- JavaScript
- Chart.js

Backend

- Python
- Flask
- SQLite

Machine Learning

- TF-IDF Vectorization
- Logistic Regression
- SGDClassifier

Dataset

- WELFake Dataset

3. Dataset Information

Cleaned dataset:

- Total articles: 62,715
- Fake news: 34,620
- Real news: 28,095

Training records: 50,172
Testing records: 12,543

The dataset was divided using stratified sampling.

4. Model Evaluation Results

Model| Accuracy
Logistic Regression| 95.10%
SGD| 95.83%

False Positive Rate

Model| False Positive Rate
Logistic Regression| 4.56%
SGD| 3.48%

Logistic Regression Confusion Matrix

| Predicted Fake| Predicted Real
Actual Fake| 6608| 316
Actual Real| 299| 5320

SGD Confusion Matrix

| Predicted Fake| Predicted Real
Actual Fake| 6683| 241
Actual Real| 282| 5337

5. How the System Works

1. User enters a news article.
2. Text is processed using TF-IDF.
3. Two Machine Learning models generate predictions.
4. Predictions are compared.
5. Results are displayed on the dashboard.
6. Prediction history is stored in SQLite.

6. Project Structure

AI_Fake_News_Detection/
├── data/
├── models/
├── ml/
├── utils/
├── reports/
├── templates/
├── static/
├── portable_model/
├── app.py
├── config.py
├── database.py
├── requirements.txt
└── README.md

7. Limitations

- Predictions are based on learned text patterns.
- The system does not independently verify news facts.
- Incorrect predictions are possible.
- Model performance depends on dataset quality.
- Manual fact-checking is recommended.

8. Evaluation Report

Detailed evaluation results are available at:

"reports/model_evaluation_results.csv"

9. Future Improvements

- Real-time news verification
- Integration with trusted fact-checking sources
- Improved model performance
- Explainable AI
- Advanced analytics

10. Disclaimer

This is an educational Machine Learning project. Predictions should not be treated as independent confirmation of whether a news article is true or false.

Author

AI & Machine Learning Project