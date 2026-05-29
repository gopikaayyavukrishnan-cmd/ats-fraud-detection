import joblib

model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")


def detect_fraud(resume_text):

    transformed_text = tfidf.transform([resume_text])

    prediction = model.predict(transformed_text)

    if prediction[0] == 1:
        return "Fraudulent Resume Detected"

    return "Resume Looks Genuine"