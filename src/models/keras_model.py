"""Main model: one global Keras network for all series, 3 outputs (h = 1, 3, 6)."""

from tensorflow import keras


def build_model(n_features, n_outputs, hidden_units=(32,), dropout=0.0, learning_rate=0.001):
    inputs = keras.Input(shape=(n_features,), name="window_features")
    x = inputs
    for units in hidden_units:
        x = keras.layers.Dense(units, activation="relu")(x)
        if dropout > 0:
            x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(n_outputs, name="log_change_by_horizon")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mae")
    return model


def fit(model, X_train, Y_train, X_val, Y_val, model_cfg, log_dir=None, epochs=None):
    """Train. With validation data: early stopping. Without: exactly `epochs` epochs.
    Returns (epochs_run, best_epoch) where best_epoch counts from 1."""
    callbacks = []
    stopper = None
    if X_val is not None:
        stopper = keras.callbacks.EarlyStopping(
            patience=model_cfg["patience"], restore_best_weights=True
        )
        callbacks.append(stopper)
    if log_dir:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=log_dir))
    history = model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val) if X_val is not None else None,
        epochs=epochs or model_cfg["epochs"],
        batch_size=model_cfg["batch_size"],
        callbacks=callbacks,
        verbose=0,
    )
    run = len(history.history["loss"])
    best = int(stopper.best_epoch) + 1 if stopper is not None else run
    return run, best
