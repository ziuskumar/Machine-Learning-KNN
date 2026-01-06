# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 12:24:52 2026

@author: ASUS
"""

#K-Nearest-Neighbours
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

data = load_iris()

df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

pd.set_option("display.max_columns", None)

print(df.head())
print(df.shape)
print(df.isnull().sum())

X = df.drop("target", axis = 1)
y = df["target"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test , y_train, y_test = train_test_split(
    X,y , test_size=0.2, random_state=42
    )

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm =  confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)
