import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout

# =========================
# SETTINGS
# =========================

IMG_SIZE = 48
BATCH_SIZE = 32
EPOCHS = 20

# =========================
# DATA PATH
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "train")

TEST_PATH = os.path.join(BASE_DIR, "train")

print("Train Path:", TRAIN_PATH)
print("Test Path:", TEST_PATH)

# =========================
# DATA GENERATOR
# =========================

train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(
    rescale=1.0 / 255
)

# =========================
# LOAD TRAIN DATA
# =========================

train_data = train_gen.flow_from_directory(
    TRAIN_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

# =========================
# LOAD TEST DATA
# =========================

test_data = test_gen.flow_from_directory(
    TEST_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print("\nEmotion Classes:")
print(train_data.class_indices)

# =========================
# CNN MODEL
# =========================

model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(48, 48, 1)
    ),

    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),

    Dense(
        256,
        activation="relu"
    ),

    Dropout(0.5),

Dense(
    5,
    activation="softmax"
)
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# TRAIN
# =========================

model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS
)

# =========================
# SAVE MODEL
# =========================

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "emotion_model.h5"
)

model.save(MODEL_PATH)

print("\n==============================")
print("MODEL SAVED SUCCESSFULLY")
print("==============================")
print(MODEL_PATH)