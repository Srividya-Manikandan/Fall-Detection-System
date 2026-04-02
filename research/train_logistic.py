# from preprocess import load_data
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd

# # -----------------------------
# # 1. Load preprocessed datasets
# # -----------------------------
# X_train, X_val, X_test, y_train, y_val, y_test = load_data()

# # ------------------------------------------------------
# # 2. Define Logistic Regression model (One-vs-Rest setup)
# # ------------------------------------------------------
# model = LogisticRegression(max_iter=1000, multi_class="ovr")

# # 3. Train the model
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
# plt.title("Confusion Matrix - Validation (Logistic Regression)")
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
# test_df = pd.DataFrame({
#     "image": pd.read_csv("data/features/all_features_test.csv")["image"],
#     "actual": y_test.values,
#     "predicted": y_test_pred
# })

# test_df.to_csv("predictions_test_logistic.csv", index=False)
# print("✅ Test predictions saved to predictions_test_logistic.csv")

from preprocess import load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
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

# ------------------------------------------------------
# 2. Define Logistic Regression model (One-vs-Rest setup)
# ------------------------------------------------------
model = LogisticRegression(max_iter=1000, multi_class="ovr")

# -----------------------------
# 3. Train the model
# -----------------------------
# (This remains the same, we only train on X_train)
model.fit(X_train, y_train)

# -----------------------------
# 4. Predict on COMBINED set
# -----------------------------
y_eval_pred = model.predict(X_eval)

print("\n=== COMBINED EVALUATION RESULTS (Logistic Regression) ===")
print("Evaluation Accuracy:", accuracy_score(y_eval, y_eval_pred))
print("\nEvaluation Classification Report:\n", classification_report(y_eval, y_eval_pred))

# -----------------------------
# 5. Confusion Matrix (EVAL)
# -----------------------------
labels = sorted(y_train.unique())
cm_eval = confusion_matrix(y_eval, y_eval_pred, labels=labels)

sns.heatmap(cm_eval, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Combined Evaluation Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------
# 6. Save COMBINED predictions
# -----------------------------
# We need to load the image paths from both val and test feature files
val_image_paths = pd.read_csv("data/features/all_features_val.csv")["image"]
test_image_paths = pd.read_csv("data/features/all_features_test.csv")["image"]