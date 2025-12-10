# ------------------------
# EfficientNetB0 for Fall Detection (Refined with Train/Val/Test)
# ------------------------

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# ------------------------
# 1. Dataset Paths
# ------------------------
train_dir = "data/dl_images/train"
val_dir   = "data/dl_images/val"
test_dir  = "data/dl_images/test"

# ------------------------
# 2. Image Parameters
# ------------------------
IMG_SIZE = (224, 224)   # EfficientNetB0 default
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

# Validation & Test data: only rescale
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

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
    shuffle=False   # important for evaluation
)

# ------------------------
# 4. Load Pretrained EfficientNetB0
# ------------------------
try:
    base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224,224,3))
except ValueError:
    print("⚠️ Pretrained weights failed to load, using random initialization.")
    base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224,224,3))

# Freeze base model
base_model.trainable = False

# ------------------------
# 5. Add Custom Classifier
# ------------------------
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(3, activation="softmax")(x)   # 3 classes: fall, sitting, standing

model = Model(inputs=base_model.input, outputs=output)

# ------------------------
# 6. Compile Model
# ------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ------------------------
# 7. Train Model
# ------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# ------------------------
# 8. Evaluate on Test Set
# ------------------------
test_loss, test_acc = model.evaluate(test_gen)
print(f"✅ Test Accuracy: {test_acc*100:.2f}%")
