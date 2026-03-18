import tensorflow as tf
from tensorflow.keras.layers import (
    Layer, Input, Dense, Dropout, Conv2D, MaxPooling2D,
    BatchNormalization, GlobalAveragePooling2D,
    GlobalMaxPooling2D, Concatenate, Reshape,
    Activation, Multiply, Add
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2

# ===============================
# CUSTOM LAYERS
# ===============================
class SpatialAveragePooling(Layer):
    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=-1, keepdims=True)

    def get_config(self):
        return super().get_config()

class SpatialMaxPooling(Layer):
    def call(self, inputs):
        return tf.reduce_max(inputs, axis=-1, keepdims=True)

    def get_config(self):
        return super().get_config()

# ===============================
# CBAM BLOCK
# ===============================
def cbam_block(input_feature, ratio=8):
    channel = input_feature.shape[-1]

    shared_dense_1 = Dense(channel // ratio, activation="relu")
    shared_dense_2 = Dense(channel)

    avg_pool = GlobalAveragePooling2D()(input_feature)
    max_pool = GlobalMaxPooling2D()(input_feature)

    avg_pool = Reshape((1, 1, channel))(avg_pool)
    max_pool = Reshape((1, 1, channel))(max_pool)

    avg_out = shared_dense_2(shared_dense_1(avg_pool))
    max_out = shared_dense_2(shared_dense_1(max_pool))

    channel_attention = Activation("sigmoid")(Add()([avg_out, max_out]))
    channel_refined = Multiply()([input_feature, channel_attention])

    avg_spatial = SpatialAveragePooling()(channel_refined)
    max_spatial = SpatialMaxPooling()(channel_refined)

    concat = Concatenate(axis=-1)([avg_spatial, max_spatial])
    spatial_attention = Conv2D(1, 7, padding="same", activation="sigmoid")(concat)

    return Multiply()([channel_refined, spatial_attention])

# ===============================
# MODEL
# ===============================
def build_cbam_dual_model(input_shape=(224, 224, 3)):

    cnn_input = Input(shape=input_shape, name="cnn_input")
    mobilenet_input = Input(shape=input_shape, name="mobilenet_input")

    # CNN BRANCH
    x = Conv2D(32, 3, activation="relu", padding="same")(cnn_input)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(128, 3, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = cbam_block(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    cnn_branch = x

    # MOBILENET BRANCH
    mobilenet_base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=mobilenet_input
    )

    for layer in mobilenet_base.layers[:-30]:
        layer.trainable = False
    for layer in mobilenet_base.layers[-30:]:
        layer.trainable = True

    m = cbam_block(mobilenet_base.output)
    m = GlobalAveragePooling2D()(m)
    m = Dense(128, activation="relu")(m)
    m = Dropout(0.4)(m)
    mobilenet_branch = m

    # FUSION
    fused = Concatenate()([cnn_branch, mobilenet_branch])
    fused = Dense(128, activation="relu")(fused)
    fused = Dropout(0.3)(fused)
    output = Dense(2, activation="softmax")(fused)

    return Model(
        inputs=[cnn_input, mobilenet_input],
        outputs=output,
        name="CBAM_DualBranch_Model"
    )
