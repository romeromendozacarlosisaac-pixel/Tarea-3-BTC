"""MLP Keras 3, backend TensorFlow por defecto (Torch solo para smoke)."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
import keras
import numpy as np
from sklearn.preprocessing import StandardScaler


def build(lag, horizon, architecture, mask, seed=42):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input((lag,))])
    for units, use in zip(architecture, mask):
        model.add(keras.layers.Dense(units, activation='relu'))
        if use:
            model.add(keras.layers.Dropout(.5))
    model.add(keras.layers.Dense(horizon))
    model.compile(optimizer='adam', loss='mse', metrics=[keras.metrics.RootMeanSquaredError(name='rmse')])
    return model


def predict(model, sx, sy, x):
    return sy.inverse_transform(model.predict(sx.transform(x), verbose=0, batch_size=256))


def fit(x, y, xv, yv, arch, mask, epochs, seed=42):
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y)
    model = build(x.shape[1], y.shape[1], arch, mask, seed)
    callbacks = [keras.callbacks.EarlyStopping(monitor='val_rmse', patience=5, restore_best_weights=True)]
    hist = model.fit(sx.transform(x), sy.transform(y), validation_data=(sx.transform(xv), sy.transform(yv)), epochs=epochs, batch_size=32, shuffle=False, verbose=0, callbacks=callbacks).history
    return model, sx, sy, hist


def refit(x, y, arch, mask, epochs):
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y)
    model = build(x.shape[1], y.shape[1], arch, mask)
    model.fit(sx.transform(x), sy.transform(y), epochs=max(1, epochs), batch_size=32, shuffle=False, verbose=0)
    return model, sx, sy
