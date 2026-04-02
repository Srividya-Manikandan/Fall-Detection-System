# from preprocess import load_data
# from sklearn.neural_network import MLPClassifier
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd
# from pathlib import Path

# # -----------------------------
# # 1. Load preprocessed datasets
# # -----------------------------
# X_train, X_val, X_test, y_train, y_val, y_test = load_data()

# # -----------------------------
# # 2. Define MLP model
# # -----------------------------
# model = MLPClassifier(
#     hidden_layer_sizes=(64, 32),  # Two hidden layers
#     activation='relu',            # ReLU activation function
#     solver='adam',                # Adam optimizer
#     max_iter=1000,                # Maximum iterations
#     random_state=42
# )

# # -----------------------------
# # 3. Train the model
# # -----------------------------
# print("Training MLP model...")
# model.fit(X_train, y_train)

# # -----------------------------
# # 4. Predict on Validation set
# # -----------------------------
# y_val_pred = model.predict(X_val)

# print("\n=== Validation Results ===")
# print("Val Accuracy:", accuracy_score(y_val, y_val_pred))
# print("\nValidation Classification Report:\n", classification_report(y_val, y_val_pred))

# # -----------------------------
# # 5. Confusion Matrix (VAL)
# # -----------------------------
# labels = sorted(y_train.unique())
# cm = confusion_matrix(y_val, y_val_pred, labels=labels)
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#             xticklabels=labels, yticklabels=labels)
# plt.title("Confusion Matrix - Validation (MLP)")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.show()

# # -----------------------------
# # 6. Predict on Test set
# # -----------------------------
# y_test_pred = model.predict(X_test)

# print("\n=== FINAL TEST RESULTS ===")
# print("Test Accuracy:", accuracy_score(y_test, y_test_pred))
# print("\nTest Classification Report:\n", classification_report(y_test, y_test_pred))

# # -----------------------------
# # 7. Save TEST predictions
# # -----------------------------
# BASE_DIR = Path(__file__).resolve().parent.parent
# test_csv = BASE_DIR / "data" / "features" / "all_features_test.csv"

# test_df = pd.DataFrame({
#     "image": pd.read_csv(test_csv)["image"],
#     "actual": y_test.values,
#     "predicted": y_test_pred
# })

# test_df.to_csv(BASE_DIR / "predictions_test_mlp.csv", index=False)
# print("✅ Test predictions saved to predictions_test_mlp.csv")

from preprocess import load_data
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import numpy as np

# -----------------------------
# 1. Load preprocessed datasets
# -----------------------------
X_train, X_val, X_test, y_train, y_val, y_test = load_data()


# Use np.concatenate for NumPy arrays
X_eval = np.concatenate((X_val, X_test))
y_eval = np.concatenate((y_val, y_test))

print(f"Training on {len(X_train)} samples.")
print(f"Evaluating on {len(X_eval)} combined (val + test) samples.")
# -----------------------------------------------

# -----------------------------
# 2. Define MLP model
# -----------------------------
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # Two hidden layers
    activation='relu',            # ReLU activation function
    solver='adam',                # Adam optimizer
    max_iter=1000,                # Maximum iterations
    random_state=42
)

# -----------------------------
# 3. Train the model
# -----------------------------
print("Training MLP model...")
# (This remains the same, we only train on X_train)
model.fit(X_train, y_train)

# -----------------------------
# 4. Predict on COMBINED set
# -----------------------------
y_eval_pred = model.predict(X_eval)

print("\n=== COMBINED EVALUATION RESULTS (MLP) ===")
print("Evaluation Accuracy:", accuracy_score(y_eval, y_eval_pred))
print("\nEvaluation Classification Report:\n", classification_report(y_eval, y_eval_pred))

# -----------------------------
# 5. Confusion Matrix (EVAL)
# -----------------------------
labels = sorted(y_train.unique())
cm_eval = confusion_matrix(y_eval, y_eval_pred, labels=labels)

sns.heatmap(cm_eval, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Combined Evaluation Confusion Matrix - MLP")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------
# 6. Save COMBINED predictions
# -----------------------------
# Note: This Path(__file__) will only work when run as a .py script
BASE_DIR = Path(__file__).resolve().parent.parent
val_csv = BASE_DIR / "data" / "features" / "all_features_val.csv"
test_csv = BASE_DIR / "data" / "features" / "all_features_test.csv"

val_image_paths = pd.read_csv(val_csv)["image"]
test_image_paths = pd.read_csv(test_csv)["image"]
all_image_paths = pd.concat([val_image_paths, test_image_paths], ignore_index=True)

eval_df = pd.DataFrame({
    "image": all_image_paths,
    "actual": y_eval,
    "predicted": y_eval_pred
})

output_csv_path = BASE_DIR / "predictions_eval_mlp.csv"
eval_df.to_csv(output_csv_path, index=False)
print(f"✅ Combined evaluation predictions saved to {output_csv_path}")