import pandas as pd
import matplotlib.pyplot as plt
import skops.io as sio

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

drug_df = pd.read_csv("data/drug.csv")

X = drug_df.drop("Drug", axis=1).values
y = drug_df.Drug.values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


categorical_col = [1, 2, 3]
numeric_col = [0, 4]

transform = ColumnTransformer(
    [
        ("encoder", OrdinalEncoder(), categorical_col),
        ("num_imputer", SimpleImputer(strategy="median"), numeric_col),
        ("num_scaler", StandardScaler(), numeric_col),
    ]
)


pipeline = Pipeline(
    [
        ("processing", transform),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print("Accuracy:", str(round(accuracy, 2) * 100) +
      "%", "F1:", round(float(f1), 2))

with open("results/metrics.txt", "w") as outfile:
    outfile.write(
        f"\nAccuracy = {round(accuracy, 2) * 100}%, F1 Score = {round(float(f1), 2)}.")

cm = confusion_matrix(y_test, predictions, labels=pipeline.classes_)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=pipeline.classes_)
disp.plot()
plt.savefig("results/model_results.png", dpi=120)

sio.dump(pipeline, "models/drug_pipeline.skops")
