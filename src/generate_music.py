from pathlib import Path
import pickle

import numpy as np
import tensorflow as tf
from music21 import stream, note, chord


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

# Load trained model
MODEL_PATH = MODEL_DIR / "music_lstm_test.keras"
MAPPING_PATH = OUTPUT_DIR / "note_mapping.pkl"
SEED_PATH = OUTPUT_DIR / "notes_test.pkl"

model = tf.keras.models.load_model(MODEL_PATH)

# Load note mappings
with open(MAPPING_PATH, "rb") as file:
    mappings = pickle.load(file)

note_to_int = mappings["note_to_int"]
int_to_note = mappings["int_to_note"]

# Load original musical events
with open(SEED_PATH, "rb") as file:
    notes = pickle.load(file)

SEQUENCE_LENGTH = 100
GENERATE_LENGTH = 100
TEMPERATURE = 1.0


def sample_prediction(probabilities, temperature=1.0):
    """Select a note/chord from the model probabilities."""
    probabilities = np.asarray(probabilities).astype("float64")
    probabilities = np.log(np.maximum(probabilities, 1e-10)) / temperature

    probabilities = np.exp(probabilities - np.max(probabilities))
    probabilities /= np.sum(probabilities)

    return np.random.choice(len(probabilities), p=probabilities)


def create_midi(predicted_events):
    """Convert predicted note/chord names into a MIDI file."""
    midi_stream = stream.Stream()

    for event in predicted_events:
        try:
            if "." in event:
                pitches = event.split(".")
                midi_chord = chord.Chord(pitches)
                midi_chord.quarterLength = 0.5
                midi_stream.append(midi_chord)
            else:
                midi_note = note.Note(event)
                midi_note.quarterLength = 0.5
                midi_stream.append(midi_note)

        except Exception as error:
            print(f"Skipped event {event}: {error}")

    output_file = OUTPUT_DIR / "generated_music.mid"
    midi_stream.write("midi", fp=str(output_file))

    return output_file


def main():
    if len(notes) < SEQUENCE_LENGTH:
        raise ValueError("Not enough notes to create a seed sequence.")

    # Use the first 100 events as the seed
    seed = notes[:SEQUENCE_LENGTH]

    # Convert seed events to integers
    pattern = [
        note_to_int[event]
        for event in seed
        if event in note_to_int
    ]

    generated_events = []

    print("Starting music generation...")
    print(f"Generating {GENERATE_LENGTH} new events...")

    for step in range(GENERATE_LENGTH):
        input_sequence = np.array(pattern[-SEQUENCE_LENGTH:])

        # Add batch dimension
        input_sequence = np.expand_dims(input_sequence, axis=0)

        # Predict next event
        prediction = model.predict(input_sequence, verbose=0)[0]

        # Sample from prediction
        predicted_index = sample_prediction(
            prediction,
            TEMPERATURE
        )

        predicted_event = int_to_note[predicted_index]
        generated_events.append(predicted_event)

        # Add prediction to the sequence
        pattern.append(predicted_index)

        if (step + 1) % 10 == 0:
            print(f"Generated {step + 1}/{GENERATE_LENGTH} events")

    # Save generated music
    output_file = create_midi(generated_events)

    print("\nMusic generation completed!")
    print(f"Generated events: {len(generated_events)}")
    print(f"MIDI file saved to: {output_file}")


if __name__ == "__main__":
    main()