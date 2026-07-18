import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, TimeDistributed, Dense, Input
from sklearn.model_selection import train_test_split
import os


# LOAD DATA

X = np.load("data/severity/X_seq.npy")
S = np.load("data/severity/S_seq.npy")

print("Data loaded")
print("X shape:", X.shape)
print("S shape:", S.shape)


# TRAIN TEST SPLIT

X_train, X_test, S_train, S_test = train_test_split(
    X, S, test_size=0.2, random_state=42
)


# BUILD BiLSTM MODEL (CORRECT)

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),

    # Bidirectional LSTM
    Bidirectional(LSTM(64, return_sequences=True)),

    # Dense per time step
    TimeDistributed(Dense(32, activation='relu')),

    # Output severity
    TimeDistributed(Dense(4, activation='linear'))
])


# COMPILE MODEL

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()


# TRAIN MODEL

history = model.fit(
    X_train,
    S_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test, S_test)
)


# EVALUATE MODEL

loss, mae = model.evaluate(X_test, S_test)

print(f"\nTest MSE: {loss:.4f}")
print(f"Test MAE: {mae:.4f}")

# SAVE MODEL

os.makedirs("outputs/models", exist_ok=True)
model.save("outputs/models/bilstm_severity_model.h5")

print("BiLSTM severity model saved!")