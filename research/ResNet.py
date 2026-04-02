# ------------------------
# ResNet (ResNet50) for Fall Detection (Final Code)
# ------------------------

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report

# ------------------------
# 1. Dataset Paths
# ------------------------
train_dir = "data/images/train"
val_dir   = "data/images/val"
test_dir  = "data/images/test"  # Test dataset

# ------------------------
# 2. Image Parameters
# ------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ------------------------
# 3. Data Generators
# ------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False  # Important for predictions alignment
)

# ------------------------
# 4. Load Pretrained ResNet50
# ------------------------
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))

# Freeze the base model layers
for layer in base_model.layers:
    layer.trainable = False

# ------------------------
# 5. Add Custom Classifier (Dynamic)
# ------------------------
# --- THIS IS THE MODIFIED SECTION ---
# Get the number of classes automatically from the data generator
num_classes = len(train_gen.class_indices)
print(f"Found {num_classes} classes: {list(train_gen.class_indices.keys())}")

# Build the classifier head
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
# Use the dynamic 'num_classes' variable here
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)
# --- END OF MODIFIED SECTION ---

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
    epochs=10  # You can increase this if needed
)

# ------------------------
# 8. Evaluate on Test Set
# ------------------------
# True labels
y_true = test_gen.classes

# Model predictions (probabilities)
y_pred_probs = model.predict(test_gen)

# Convert probabilities to class indices
y_pred = np.argmax(y_pred_probs, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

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

# ------------------------
# 9. Visualize Test Predictions (Optional)
# ------------------------
NUM_IMAGES = 12  # Number of sample test images to display
# Ensure we don't try to show more images than we have
NUM_IMAGES = min(NUM_IMAGES, len(test_gen.filepaths)) 

plt.figure(figsize=(20, 12))

for i in range(NUM_IMAGES):
    img_path = test_gen.filepaths[i]
    img = load_img(img_path, target_size=(224, 224))
    
    true_label = class_labels[y_true[i]]
    pred_label = class_labels[y_pred[i]]
    
    color = "green" if true_label == pred_label else "red"
    
    plt.subplot(3, 4, i+1)
    plt.imshow(img)
    plt.title(f"Pred: {pred_label}\nTrue: {true_label}", color=color)
    plt.axis("off")

plt.tight_layout()
plt.show()