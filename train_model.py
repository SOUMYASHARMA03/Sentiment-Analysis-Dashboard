import pandas as pd
import pickle
import nltk
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords')

ps = PorterStemmer()

# Emotion labels
emotion_map = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}

# Text cleaning
def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()

    text = [ps.stem(word) for word in text if word not in stopwords.words('english')]

    return " ".join(text)

# Label conversion
label_dict = {
    "sadness": 0,
    "joy": 1,
    "love": 2,
    "anger": 3,
    "fear": 4,
    "surprise": 5
}

# Load dataset
def load_file(path):
    texts = []
    labels = []

    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split(';')

            if len(parts) == 2:
                texts.append(clean_text(parts[0]))
                labels.append(label_dict[parts[1]])

    return texts, labels

# Load training and testing data
X_train, y_train = load_file('dataset/train.txt')
X_test, y_test = load_file('dataset/test.txt')

# Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model training
model = LogisticRegression(max_iter=200)

model.fit(X_train_vec, y_train)

# Predictions
predictions = model.predict(X_test_vec)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open('model/emotion_model.pkl', 'wb'))
pickle.dump(vectorizer, open('model/emotion_vectorizer.pkl', 'wb'))

print("Emotion model trained and saved successfully!")