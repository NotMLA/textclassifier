from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- TRAIN MODEL ----------------
def train_model(texts, labels):
    vectorizer = TfidfVectorizer()

    X = vectorizer.fit_transform(texts)

    model = LogisticRegression()
    model.fit(X, labels)

    return model, vectorizer


# ---------------- PREDICT ----------------
def predict(model, vectorizer, text):
    X = vectorizer.transform([text])

    prediction = model.predict(X)[0]
    confidence = model.predict_proba(X)[0].max()

    return prediction, confidence