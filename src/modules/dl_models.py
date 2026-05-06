"""
dl_models.py
============

Deep learning model definitions for EEG emotion classification using
time-frequency inputs.

This module defines **architecture only**:
  1. A pure CNN model.
  2. A CNN-LSTM model to capture temporal dependencies.

Expected input shape for both models (channels-last):
    input_shape = (freq_bins, time_frames, channels)

No data loading, preprocessing, or training loops are defined here.
"""

from __future__ import annotations

from typing import Sequence

import tensorflow as tf


def build_cnn_emotion_model(
    input_shape: Sequence[int],
    n_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build a convolutional network for time-frequency EEG inputs.

    Args:
        input_shape:
            (freq_bins, time_frames, channels), e.g. (64, 64, 4).
        n_classes:
            Number of emotion classes.
        learning_rate:
            Learning rate for Adam optimizer.

    Returns:
        A compiled `tf.keras.Model`.
    """
    inputs = tf.keras.Input(shape=tuple(input_shape), name="tf_input")

    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="proba")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_emotion_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_lstm_emotion_model(
    input_shape: Sequence[int],
    n_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build a CNN-LSTM hybrid model for time-frequency EEG inputs.

    Strategy:
      - Treat the time dimension as a sequence.
      - At each time step, use the frequency × channels as features.
      - Use stacked LSTMs to capture temporal dependencies across frames.

    Args:
        input_shape:
            (freq_bins, time_frames, channels).
        n_classes:
            Number of emotion classes.
        learning_rate:
            Learning rate for Adam optimizer.

    Returns:
        A compiled `tf.keras.Model`.
    """
    freq_bins, time_frames, channels = input_shape
    inputs = tf.keras.Input(shape=tuple(input_shape), name="tf_input")

    # Rearrange to (batch, time_frames, freq_bins, channels)
    x = tf.keras.layers.Permute((2, 1, 3), name="permute_time_first")(inputs)

    # Optional small convolution across frequency × channels per time step
    # to learn local spectral patterns before LSTM.
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
        ),
        name="td_conv2d",
    )(x)
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.BatchNormalization(), name="td_bn"
    )(x)
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.MaxPool2D(pool_size=(2, 2)), name="td_pool"
    )(x)

    # Flatten frequency × channel dimensions, keep time as sequence axis.
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Flatten(), name="td_flatten"
    )(x)  # (batch, time_frames, features)

    # LSTM stack to capture temporal dependencies
    x = tf.keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(x)
    x = tf.keras.layers.LSTM(64, name="lstm_2")(x)
    x = tf.keras.layers.Dropout(0.4)(x)

    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="proba")(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="cnn_lstm_emotion_model",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

