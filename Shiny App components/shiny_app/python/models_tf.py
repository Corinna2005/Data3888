"""TensorFlow/Keras architectures matching code_outputs notebooks."""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0

from config import GROUPED_CLASSES, IMG_SIZE

NUM_CLASSES = len(GROUPED_CLASSES)


def build_simple_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    inp = keras.Input(shape=input_shape)
    x = inp
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = Model(inp, out, name="Simple_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def conv_block(x, filters, pool=True, dropout=0.0):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if pool:
        x = layers.MaxPool2D(2)(x)
    if dropout > 0:
        x = layers.SpatialDropout2D(dropout)(x)
    return x


def build_deeper_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=input_shape)
    x = conv_block(inputs, 32, pool=True, dropout=0.1)
    x = conv_block(x, 64, pool=True, dropout=0.1)
    x = conv_block(x, 128, pool=True, dropout=0.2)
    x = conv_block(x, 256, pool=True, dropout=0.2)
    x = conv_block(x, 512, pool=False, dropout=0.0)
    x = layers.GlobalMaxPooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, name="logits")(x)
    model = Model(inputs, outputs, name="DeeperStageCNN")
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.05)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4, clipnorm=1.0),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


def build_efficientnet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES, trainable_backbone=False):
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base.trainable = trainable_backbone
    inp = base.input
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = Model(inp, out, name="EfficientNetB0")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def get_tf_builder(model_name: str):
    builders = {
        "Simple CNN": build_simple_cnn,
        "Deeper CNN": build_deeper_cnn,
        "EfficientNetB0": build_efficientnet,
    }
    if model_name not in builders:
        raise ValueError(f"Not a TensorFlow model: {model_name}")
    return builders[model_name]


def predict_probs(model, batch, model_name: str):
    """Return softmax probabilities (N, num_classes)."""
    out = model.predict(batch, verbose=0)
    if model_name == "Deeper CNN":
        return tf.nn.softmax(out, axis=1).numpy()
    return out
