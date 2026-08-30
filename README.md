# 🎵 AI Music Generation using LSTM

An Artificial Intelligence project that uses a Long Short-Term Memory (LSTM) neural network to learn patterns from MIDI music and generate new musical sequences.

## 📌 Project Overview

This project demonstrates AI-based music generation using a deep-learning LSTM model.

The system:

1. Collects MIDI music data.
2. Extracts notes and chords using `music21`.
3. Converts musical events into numerical sequences.
4. Trains an LSTM neural network using TensorFlow/Keras.
5. Generates new musical events.
6. Converts the generated events into a MIDI file.

## 🎯 Objectives

- Understand MIDI music data processing.
- Extract notes and chords from MIDI files.
- Prepare sequential data for deep learning.
- Build an LSTM-based music generation model.
- Generate new music using the trained model.
- Save the generated composition as a MIDI file.

## 🧠 Technologies Used

- Python 3.11
- TensorFlow
- Keras
- music21
- NumPy
- MIDI
- LSTM / RNN
- VS Code

## 📂 Dataset

This project uses the MAESTRO MIDI dataset, which contains classical piano performances in MIDI format.

The dataset is stored locally in:

```text
dataset/maestro-v3.0.0/


code alpha3/
│
├── dataset/
│   └── maestro-v3.0.0/
│
├── models/
│   └── music_lstm_test.keras
│
├── output/
│   ├── notes_test.pkl
│   ├── X_test.npy
│   ├── y_test.npy
│   ├── note_mapping.pkl
│   └── generated_music.mid
│
├── src/
│   ├── preprocess.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── generate_music.py
│
├── requirements.txt
├── README.md
└── .gitignore




MIDI Dataset
     ↓
music21
     ↓
Extract Notes & Chords
     ↓
Create Numerical Sequences
     ↓
LSTM Neural Network
     ↓
Predict Next Musical Event
     ↓
Generate New Sequence
     ↓
Convert to MIDI
     ↓
generated_music.mid