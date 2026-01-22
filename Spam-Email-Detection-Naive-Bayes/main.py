import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1",
    usecols=[0, 1],
    names=["label", "message"],
    header=0
)

df.dropna(inplace=True)
df["label"] = df["label"].map({"ham": 0, "spam": 1})
df = df[df["label"].isin([0, 1])]

print("\nDataset Size:", df.shape)
print("\nClass Distribution:")
print(df["label"].value_counts())

X = df["message"]
y = df["label"]

# =========================
# 2. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 3. TF-IDF Vectorization
# =========================
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=3000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =========================
# 4. Multinomial Naive Bayes
# =========================
mnb = MultinomialNB()
mnb.fit(X_train_tfidf, y_train)

y_pred_mnb = mnb.predict(X_test_tfidf)

print("\n📌 Multinomial Naive Bayes Results")
print("Accuracy :", accuracy_score(y_test, y_pred_mnb))
print("Precision:", precision_score(y_test, y_pred_mnb, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_mnb, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred_mnb, zero_division=0))

print("\nClassification Report (Multinomial NB):")
print(classification_report(y_test, y_pred_mnb))

# =========================
# 5. Confusion Matrix
# =========================
cm = confusion_matrix(y_test, y_pred_mnb)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.show()

# =========================
# 6. Gaussian Naive Bayes
# =========================
gnb = GaussianNB()
gnb.fit(X_train_tfidf.toarray(), y_train)

y_pred_gnb = gnb.predict(X_test_tfidf.toarray())

print("\n📌 Gaussian Naive Bayes Results")
print("Accuracy :", accuracy_score(y_test, y_pred_gnb))
print("Precision:", precision_score(y_test, y_pred_gnb, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_gnb, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred_gnb, zero_division=0))

# =========================
# 7. Sample Prediction
# =========================
sample_email = ["Congratulations! You have won a free prize. Click now"]

sample_vec = vectorizer.transform(sample_email)
prediction = mnb.predict(sample_vec)

print("\n📌 Sample Prediction")
print("Email:", sample_email[0])
print("Prediction:", "Spam" if prediction[0] == 1 else "Not Spam")
