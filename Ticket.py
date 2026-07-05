# ============================================================
# SUPPORT TICKET CLASSIFICATION
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("customer_support_tickets.csv")

print("Dataset Loaded Successfully")
print(df.head())

# ============================================================
# KEEP REQUIRED COLUMNS
# ============================================================

df = df[["Ticket Description", "Ticket Priority"]]

# Remove missing values
df.dropna(inplace=True)

print("\nDataset Shape:", df.shape)

# ============================================================
# FEATURES AND LABELS
# ============================================================

X = df["Ticket Description"]
y = df["Ticket Priority"]

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================================================
# MACHINE LEARNING PIPELINE
# ============================================================

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])

# ============================================================
# TRAIN MODEL
# ============================================================

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ============================================================
# PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", round(accuracy*100,2), "%")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=model.classes_)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()

# ============================================================
# PRIORITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(6,4))

df["Ticket Priority"].value_counts().plot(kind="bar")

plt.title("Ticket Priority Distribution")

plt.xlabel("Priority")

plt.ylabel("Count")

plt.show()

# ============================================================
# TEST CUSTOM TICKETS
# ============================================================

print("\n==============================")

while True:

    text = input("\nEnter Ticket Description (type exit to stop): ")

    if text.lower() == "exit":
        break

    prediction = model.predict([text])[0]

    print("Predicted Priority :", prediction)

print("\nProgram Completed Successfully.")