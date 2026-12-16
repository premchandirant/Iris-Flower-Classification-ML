
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dataset_path = os.path.join(base_path, "Dataset", "Iris.csv")
visualization_path = os.path.join(base_path, "Visualizations")
source_path = os.path.join(base_path, "Source_Code")

os.makedirs(visualization_path, exist_ok=True)
os.makedirs(source_path, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# 2. Data exploration
print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Distribution:")
print(df["Species"].value_counts())

# 3. Species distribution graph
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Species", hue="Species",
              palette="viridis", legend=False)
plt.title("Distribution of Iris Flower Species")
plt.xlabel("Flower Species")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig(os.path.join(visualization_path, "species_distribution.png"), dpi=300)
plt.close()

# 4. Feature pairplot
pair_plot = sns.pairplot(
    df.drop(columns=["Id"]),
    hue="Species",
    palette="viridis",
    diag_kind="hist"
)
pair_plot.fig.suptitle(
    "Pairwise Relationships of Iris Flower Features",
    y=1.02
)
pair_plot.fig.savefig(
    os.path.join(visualization_path, "iris_feature_pairplot.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close("all")

# 5. Correlation heatmap
correlation = df.drop(columns=["Id", "Species"]).corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation, annot=True, cmap="coolwarm",
            fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Iris Flower Features")
plt.tight_layout()
plt.savefig(os.path.join(visualization_path, "iris_correlation_heatmap.png"), dpi=300)
plt.close()

# 6. Feature selection and encoding
X = df.drop(columns=["Id", "Species"])
y = df["Species"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 8. Define machine learning models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "K-Nearest Neighbors": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 9. Train and compare models
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy
    print(f"{name}: {accuracy * 100:.2f}%")

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)
print("Best Accuracy:", f"{results[best_model_name] * 100:.2f}%")

# 10. Detailed evaluation
y_pred = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))

# 11. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig(
    os.path.join(visualization_path, "iris_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 12. New flower prediction
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

prediction = best_model.predict(new_flower)
predicted_species = label_encoder.inverse_transform(prediction)

print("\nNew Flower Prediction:", predicted_species[0])

# 13. Save trained model
model_data = {
    "model": best_model,
    "label_encoder": label_encoder,
    "feature_names": list(X.columns)
}

joblib.dump(
    model_data,
    os.path.join(source_path, "iris_classification_model.pkl")
)

print("\nProject completed successfully!")
