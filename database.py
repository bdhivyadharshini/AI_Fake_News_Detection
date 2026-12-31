import sqlite3

DATABASE_NAME = "news_history.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_NAME)
    connection.row_factory = sqlite3.Row
    return connection


def create_table():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS news_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news_text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            logistic_prediction INTEGER,
            sgd_prediction INTEGER,
            logistic_score REAL,
            sgd_score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(news_text, result, logistic_prediction,
                    sgd_prediction, logistic_score, sgd_score):

    connection = get_connection()

    connection.execute("""
        INSERT INTO news_history (
            news_text,
            prediction,
            logistic_prediction,
            sgd_prediction,
            logistic_score,
            sgd_score
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        news_text,
        result,
        logistic_prediction,
        sgd_prediction,
        logistic_score,
        sgd_score
    ))

    connection.commit()
    connection.close()


def get_statistics():

    connection = get_connection()

    total_checked = connection.execute(
        "SELECT COUNT(*) FROM news_history"
    ).fetchone()[0]

    real_count = connection.execute(
        "SELECT COUNT(*) FROM news_history WHERE prediction = 'REAL NEWS'"
    ).fetchone()[0]

    fake_count = connection.execute(
        "SELECT COUNT(*) FROM news_history WHERE prediction = 'FAKE NEWS'"
    ).fetchone()[0]

    review_count = connection.execute(
        """SELECT COUNT(*) FROM news_history
           WHERE prediction LIKE '%DISAGREE%'"""
    ).fetchone()[0]

    connection.close()

    return {
        "total_checked": total_checked,
        "real_count": real_count,
        "fake_count": fake_count,
        "review_count": review_count
    }


def get_history():

    connection = get_connection()

    history = connection.execute("""
        SELECT *
        FROM news_history
        ORDER BY id DESC
        LIMIT 10
    """).fetchall()

    connection.close()

    return history