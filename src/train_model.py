from pathlib import Path

import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load prepared data
X = np.load(OUTPUT_DIR / "X_test.npy")
y = np.load(OUTPUT_DIR / "y_test.npy")

with open(OUTPUT_DIR / "note_mapping.pkl", "rb") as file:
    mappings = pickle.load(file)

note_to_int = mappings["note_to_int"]

VOCAB_SIZE = len(note_to_int)
SEQUENCE_LENGTH = X.shape[1]

print(f"Training samples: {len(X)}")
print(f"Sequence length: {SEQUENCE_LENGTH}")
print(f"Vocabulary size: {VOCAB_SIZE}")


# LSTM model
model = Sequential([
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=128,
        input_length=SEQUENCE_LENGTH
    ),

    LSTM(256, return_sequences=True),
    Dropout(0.3),

    LSTM(256),
    Dropout(0.3),

    Dense(VOCAB_SIZE, activation="softmax")
])


model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam"
)

model.summary()


# Short test training
print("\nStarting LSTM test training...")

history = model.fit(
    X,
    y,
    batch_size=64,
    epochs=1,
    validation_split=0.1
)


# Save model
model_path = MODEL_DIR / "music_lstm_test.keras"
model.save(model_path)

print("\nLSTM test training completed!")
print(f"Model saved to: {model_path}")