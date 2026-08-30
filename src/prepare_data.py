from pathlib import Path
import pickle
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "output" / "notes_test.pkl"
OUTPUT_DIR = BASE_DIR / "output"

# Number of previous events the LSTM will use
SEQUENCE_LENGTH = 100


def main():
    # Load extracted musical events
    with open(INPUT_FILE, "rb") as file:
        notes = pickle.load(file)

    print(f"Loaded musical events: {len(notes)}")

    # Create vocabulary
    unique_notes = sorted(set(notes))

    note_to_int = {
        note: number for number, note in enumerate(unique_notes)
    }

    int_to_note = {
        number: note for note, number in note_to_int.items()
    }

    print(f"Unique notes/chords: {len(unique_notes)}")

    # Create input sequences and targets
    network_input = []
    network_output = []

    for i in range(len(notes) - SEQUENCE_LENGTH):
        sequence = notes[i:i + SEQUENCE_LENGTH]
        target = notes[i + SEQUENCE_LENGTH]

        network_input.append(
            [note_to_int[item] for item in sequence]
        )

        network_output.append(note_to_int[target])

    # Convert to NumPy arrays
    X = np.array(network_input, dtype=np.int32)
    y = np.array(network_output, dtype=np.int32)

    print(f"Input shape: {X.shape}")
    print(f"Output shape: {y.shape}")

    # Save training data
    np.save(OUTPUT_DIR / "X_test.npy", X)
    np.save(OUTPUT_DIR / "y_test.npy", y)

    # Save vocabulary
    with open(OUTPUT_DIR / "note_mapping.pkl", "wb") as file:
        pickle.dump(
            {
                "note_to_int": note_to_int,
                "int_to_note": int_to_note,
            },
            file,
        )

    print("\nTraining-data preparation completed!")
    print("Saved:")
    print(" - output/X_test.npy")
    print(" - output/y_test.npy")
    print(" - output/note_mapping.pkl")


if __name__ == "__main__":
    main()