import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("spam.csv", sep="\t", names=["label", "message"])

# Convert Labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Convert Text into Numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])

# Target Column
y = df["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test Accuracy
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

# User Input
while True:

    user_message = input("\nEnter Message: ")

    message_vector = vectorizer.transform([user_message])

    prediction = model.predict(message_vector)

    if prediction[0] == 1:
        print("🚨 Spam Message")
    else:
        print("✅ Not Spam")

    choice = input("\nCheck another message? (yes/no): ")

    if choice.lower() != "yes":
        break