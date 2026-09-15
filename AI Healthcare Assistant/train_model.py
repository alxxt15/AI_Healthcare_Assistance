import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. Load the dataset
data = pd.read_csv("dataset/healthcare_dataset.csv")

print("Dataset loaded successfully!")

print(data.head())


# 2. Separate input and output

X = data.drop("disease", axis=1)

y = data["disease"]


# 3. Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# 4. Create the Random Forest model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# 5. Train the model

model.fit(X_train, y_train)

print("Model training completed!")


# 6. Test the model

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# 7. Display classification report

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# 8. Create model folder

os.makedirs("model", exist_ok=True)


# 9. Save the trained model

joblib.dump(
    model,
    "model/healthcare_model.pkl"
)

print("\nModel saved successfully!")

print("Location: model/healthcare_model.pkl")