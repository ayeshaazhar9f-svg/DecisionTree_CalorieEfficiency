# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import joblib


# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("../data/calorie_efficiency_dataset.csv")

print("First 5 Rows:")
print(df.head())


# =========================
# DATASET INFORMATION
# =========================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# =========================
# PREPROCESSING
# =========================

# Encode target column

le = LabelEncoder()

df['calorie_efficiency'] = le.fit_transform(df['calorie_efficiency'])

print("\nEncoded Target Values:")
print(df['calorie_efficiency'].unique())


# =========================
# FEATURES AND TARGET
# =========================

X = df.drop('calorie_efficiency', axis=1)

y = df['calorie_efficiency']


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# =========================
# TRAIN MODEL
# =========================

model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)


# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(X_test)


# =========================
# EVALUATION
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()


# =========================
# DECISION TREE VISUALIZATION
# =========================

plt.figure(figsize=(20, 10))

plot_tree(
    model,
    filled=True,
    feature_names=X.columns,
    class_names=True
)

plt.show()


# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "decision_tree_model.pkl")

print("\nModel saved successfully!")