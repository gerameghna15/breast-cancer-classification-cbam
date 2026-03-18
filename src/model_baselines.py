import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Conv2D, MaxPooling2D,
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2

# ===============================
# CNN BASELINE
# ===============================
def build_cnn_baseline(input_shape=(224, 224, 3)):
    inputs = Input(shape=input_shape)

    x = Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(128, 3, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)

    outputs = Dense(2, activation="softmax")(x)

    return Model(inputs, outputs, name="CNN_Baseline")


# ===============================
# MOBILENET BASELINE
# ===============================
def build_mobilenet_baseline(input_shape=(224, 224, 3)):
    inputs = Input(shape=input_shape)

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs
    )

    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.4)(x)

    outputs = Dense(2, activation="softmax")(x)

    return Model(inputs, outputs, name="MobileNet_Baseline")
