import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preprocess import clean_text

# Example Somali dataset
data = {
    "text": [
        "Dalka Soomaaliya wuxuu leeyahay taariikh dheer", 
        "Ciyaaraha waa muhiim dhalinyarada", 
        "Xukuumadda cusub waxay qaaday tallaabooyin muhiim ah",
        "Kubadda cagta waa ciyaar caalami ah",
        "Waxbarashadu waa muhiim horumarka bulshada"
    ],
    "label": ["politics", "sports", "politics", "sports", "education"]
}
df = pd.DataFrame(data)

# Clean text
df["text"] = df["text"].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred))
