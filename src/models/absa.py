
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression


ASPECT_CATEGORIES = (
    "food",
    "service",
    "price",
    "ambiance",
)

ID_TO_SENTIMENT = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def prepare_absa_input(
    text: str,
    aspect_category: str,
) -> str:
    """
    Combine the requested aspect category with the review text.
    """

    category = aspect_category.strip().lower()

    if category not in ASPECT_CATEGORIES:
        raise ValueError(
            f"Unsupported aspect category: {aspect_category}"
        )

    return f"[ASPECT] {category} [REVIEW] {text.strip()}"


def build_absa_pipeline() -> Pipeline:
    """
    Build a TF-IDF and Logistic Regression ABSA classifier.
    """

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=35000,
        sublinear_tf=True,
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        max_features=35000,
        sublinear_tf=True,
    )

    features = FeatureUnion([
        ("word_tfidf", word_vectorizer),
        ("char_tfidf", char_vectorizer),
    ])

    classifier = LogisticRegression(
        C=1.5,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])


def prepare_dataset(df: pd.DataFrame):
    """
    Convert dataset rows into aspect-conditioned model inputs.
    """

    required_columns = {
        "text",
        "aspect_category",
        "sentiment_id",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    inputs = [
        prepare_absa_input(text, category)
        for text, category in zip(
            df["text"],
            df["aspect_category"],
        )
    ]

    labels = df["sentiment_id"].astype(int).to_numpy()

    return inputs, labels


def train_absa_model(
    train_df: pd.DataFrame,
) -> Pipeline:
    """
    Train the aspect-conditioned sentiment classifier.
    """

    X_train, y_train = prepare_dataset(train_df)

    model = build_absa_pipeline()
    model.fit(X_train, y_train)

    return model


def predict_aspect_sentiment(
    model: Pipeline,
    text: str,
    aspect_category: str,
) -> dict:
    """
    Predict sentiment for one specified aspect.
    """

    model_input = prepare_absa_input(
        text,
        aspect_category,
    )

    predicted_id = int(model.predict([model_input])[0])

    probabilities = model.predict_proba([model_input])[0]

    probability_by_sentiment = {
        ID_TO_SENTIMENT[int(class_id)]: float(probability)
        for class_id, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    return {
        "aspect_category": aspect_category.lower(),
        "sentiment": ID_TO_SENTIMENT[predicted_id],
        "confidence": float(max(probabilities)),
        "probabilities": probability_by_sentiment,
    }


def save_absa_model(
    model: Pipeline,
    output_path: Path,
) -> None:
    """
    Save the trained ABSA model.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, output_path)


def load_absa_model(
    model_path: Path,
) -> Pipeline:
    """
    Load a previously trained ABSA model.
    """

    return joblib.load(model_path)
