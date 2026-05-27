import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

nltk.download('stopwords')

df = pd.read_csv('dataset/spam.csv', encoding='latin-1')

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

print("\nDataset Sample:\n")
print(df.head())

df['label_num'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

ps = PorterStemmer()

stop_words = set(stopwords.words('english'))

def preprocess_text(text):

    text = text.lower()

    text = ''.join(
        char for char in text
        if char not in string.punctuation
    )

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    words = [
        ps.stem(word)
        for word in words
    ]

    return " ".join(words)

df['processed_message'] = df['message'].apply(preprocess_text)

print("\nProcessed Messages:\n")
print(df[['message', 'processed_message']].head())

tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(
    df['processed_message']
).toarray()

y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = MultinomialNB()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:\n")
print(accuracy)

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

def predict_message(message):

    processed = preprocess_text(message)

    vector = tfidf.transform([processed]).toarray()

    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "Spam"
    else:
        return "Ham"

msg1 = "Congratulations! You won a free iPhone"
msg2 = "Are you coming to class tomorrow"

print("\nCustom Predictions:\n")

print(msg1, "=>", predict_message(msg1))
print(msg2, "=>", predict_message(msg2))