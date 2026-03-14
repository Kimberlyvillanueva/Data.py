import pandas as pd

df = pd.read_excel("DATA SET (1).xlsx")
print(df.head())

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_excel("DATA SET (1).xlsx")

X = data[["Study Hours", "Attendance", "Assignment Score"]]
y = data["Result"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
