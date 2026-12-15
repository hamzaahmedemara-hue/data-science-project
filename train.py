import os
import matplotlib.pyplot as plt
import pandas as pd
import skops.io as sio
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("Model", exist_ok=True)
os.makedirs("Results", exist_ok=True)

# 1. Load and shuffle data (prevents ordering bias)
df = pd.read_csv("Data/soil_measures.csv")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X = df[["N", "P", "K", "ph"]]
y = df["crop"]

# 2. Train/test split (stratified so every crop is balanced)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessing + Model Pipeline (median imputation -> scaling -> RandomForest)
num_cols = ["N", "P", "K", "ph"]
num_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[("num", num_pipeline, num_cols)]
)

pipe = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

pipe.fit(X_train, y_train)

# 4. Evaluate and save metrics + confusion matrix
predictions = pipe.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print(f"Accuracy: {accuracy:.2%} | Macro F1: {f1:.2f}")

with open("Results/metrics.txt", "w") as outfile:
    outfile.write(f"Accuracy: {accuracy:.2%}\n")
    outfile.write(f"F1 Score: {f1:.2f}\n")

cm = confusion_matrix(y_test, predictions, labels=pipe.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipe.classes_)
disp.plot(xticks_rotation=30)
plt.title("Crop Prediction Confusion Matrix")
plt.tight_layout()
plt.savefig("Results/confusion_matrix.png", dpi=120)
plt.close()

# 5. Save pipeline securely with skops
sio.dump(pipe, "Model/crop_pipeline.skops")
print("Saved Model/crop_pipeline.skops")
