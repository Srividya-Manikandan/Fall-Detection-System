# ==========================================
#  MobileNetV2 for Fall Detection (Train / Val / Test)
# ==========================================

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------------
# 1️ Dataset Paths
# -----------------------------
train_dir = "data/images/train"
val_dir   = "data/images/val"
test_dir  = "data/images/test"

# -----------------------------
# 2️ Image Parameters
# -----------------------------
IMG_SIZE = (224, 224)   # MobileNetV2 expects 224x224 input
BATCH_SIZE = 32

# -----------------------------
# 3️ Data Preparation
# -----------------------------
# Data augmentation for the training set (adds variety to images)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Validation and test data are only rescaled — no augmentation
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

# Create generators that automatically read images from folders
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb'
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb'
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=False   # Important for correct confusion matrix
)

# -----------------------------
# 4️ Build the MobileNetV2 Model
# -----------------------------
num_classes = len(train_gen.class_indices)  # Automatically get number of classes

# Load the pretrained MobileNetV2 base model (without the top layer)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model layers so their weights don't change initially
base_model.trainable = False

# Add a custom classification head on top of MobileNetV2
x = base_model.output
x = GlobalAveragePooling2D()(x)     # Converts feature maps into a single vector
x = Dropout(0.5)(x)                 # Prevents overfitting
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation='softmax')(x)

# Combine base + custom head into one full model
mobilenetv2_model = Model(inputs=base_model.input, outputs=outputs)

# -----------------------------
# 5️ Compile the Model
# -----------------------------
mobilenetv2_model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 6️ Train the Model
# -----------------------------
history = mobilenetv2_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    verbose=1
)

# -----------------------------
# 7️ Evaluate on Test Data
# -----------------------------
test_loss, test_acc = mobilenetv2_model.evaluate(test_gen)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# -----------------------------
# 8️ Generate Predictions and Reports
# -----------------------------
# True labels
y_true = test_gen.classes

# Model predictions (probabilities)
y_pred_probs = mobilenetv2_model.predict(test_gen)

# Convert predicted probabilities to class indices
y_pred = np.argmax(y_pred_probs, axis=1)

# Get class names in the same order
class_labels = list(test_gen.class_indices.keys())

# -----------------------------
#  Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.title("Confusion Matrix (Test Data)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# -----------------------------
# Classification Report
# -----------------------------
print("\n Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))
