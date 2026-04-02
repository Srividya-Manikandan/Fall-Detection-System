# ------------------------
# VGG16 for Fall Detection (Train, Val, Test)
# ------------------------

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam

# ------------------------
# 1. Dataset Paths
# ------------------------
train_dir = "data/images/train"
val_dir   = "data/images/val"
test_dir  = "data/images/test"

# ------------------------
# 2. Image Parameters
# ------------------------
IMG_SIZE = (224, 224)   # Required for VGG16
BATCH_SIZE = 32

# ------------------------
# 3. Data Generators
# ------------------------
# Training data with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Validation & test data: only rescale
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False   # important for correct evaluation
)

# ------------------------
# 4. Load Pretrained VGG16
# ------------------------
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))

# Freeze convolutional layers
for layer in base_model.layers:
    layer.trainable = False

# ------------------------
# 5. Add Custom Classifier
# ------------------------
x = Flatten()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# ------------------------
# 6. Compile Model
# ------------------------
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# ------------------------
# 7. Train Model
# ------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# Save the trained model
import os
os.makedirs("models", exist_ok=True)
model.save("models/vggnet_model.h5")
print("✅ Saved VGGNet model to models/vggnet_model.h5")

# ------------------------
# 8. Evaluate on Test Set
# ------------------------
test_loss, test_acc = model.evaluate(test_gen)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# ------------------------
# 9. Confusion Matrix & Classification Report (with Heatmap)
# ------------------------
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# True labels
y_true = test_gen.classes

# Model predictions (probabilities)
y_pred_probs = model.predict(test_gen)

# Convert probabilities to class indices
y_pred = np.argmax(y_pred_probs, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Class labels (e.g., ['fall', 'no_fall', 'sitting'])
class_labels = list(test_gen.class_indices.keys())

# Display confusion matrix as heatmap
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.title("Confusion Matrix (Test Data)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))
