import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset

df = pd.read_csv("dataset.csv")

# Features and labels

X = df['Resume_Text']
y = df['Fraud']

# Convert text into numerical vectors

tfidf = TfidfVectorizer()
X_vectorized = tfidf.fit_transform(X)

# Train model

model = RandomForestClassifier()
model.fit(X_vectorized, y)

# Save files

joblib.dump(model, 'model.pkl')
joblib.dump(tfidf, 'tfidf.pkl')

print("Model trained successfully")