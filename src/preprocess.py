from pathlib import Path
import pickle
from music21 import converter, note, chord

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "maestro-v3.0.0"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)


def extract_notes(midi_path):
    """Extract notes and chords from one MIDI file."""
    try:
        score = converter.parse(str(midi_path))
        notes = []

        for element in score.flatten().notes:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))

            elif isinstance(element, chord.Chord):
                chord_notes = ".".join(
                    str(pitch) for pitch in element.pitches
                )
                notes.append(chord_notes)

        return notes

    except Exception as error:
        print(f"Skipped: {midi_path.name} -> {error}")
        return []


def main():
    midi_files = list(DATASET_DIR.rglob("*.midi"))

    print(f"Found {len(midi_files)} MIDI files.")

    # First test: process only 20 files
    test_files = midi_files[:20]

    all_notes = []

    for index, midi_file in enumerate(test_files, start=1):
        print(f"Processing {index}/{len(test_files)}: {midi_file.name}")

        notes = extract_notes(midi_file)
        all_notes.extend(notes)

    output_file = OUTPUT_DIR / "notes_test.pkl"

    with open(output_file, "wb") as file:
        pickle.dump(all_notes, file)

    print("\nPreprocessing test completed!")
    print(f"Files processed: {len(test_files)}")
    print(f"Total notes/chords extracted: {len(all_notes)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()