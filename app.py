from flask import Flask, render_template, request
from ml.portable_predict import predict_news
from database import (
    create_table,
    save_prediction,
    get_statistics,
    get_history
)

app = Flask(__name__)

create_table()


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    logistic_prediction = None
    sgd_prediction = None
    logistic_score = None
    sgd_score = None
    error = None
    news_text = ""

    if request.method == "POST":

        news_text = request.form.get("news_text", "").strip()

        if not news_text:
            error = "Please enter some news text."

        else:
            try:
                prediction_result = predict_news(news_text)

                result = prediction_result["prediction"]
                logistic_prediction = prediction_result["logistic_prediction"]
                sgd_prediction = prediction_result["sgd_prediction"]
                logistic_score = prediction_result["logistic_score"]
                sgd_score = prediction_result["sgd_score"]

                save_prediction(
                    news_text,
                    result,
                    logistic_prediction,
                    sgd_prediction,
                    logistic_score,
                    sgd_score
                )

            except Exception as e:
                error = "Prediction failed. Please try again."
                print("Prediction error:", e)

    statistics = get_statistics()
    history = get_history()

    return render_template(
        "index.html",
        result=result,
        news_text=news_text,
        logistic_prediction=logistic_prediction,
        sgd_prediction=sgd_prediction,
        logistic_score=logistic_score,
        sgd_score=sgd_score,
        error=error,
        total_checked=statistics["total_checked"],
        real_count=statistics["real_count"],
        fake_count=statistics["fake_count"],
        review_count=statistics["review_count"],
        history=history
    )


if __name__ == "__main__":
    app.run(debug=True)