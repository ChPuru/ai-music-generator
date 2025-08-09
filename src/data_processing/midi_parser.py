# src/data_processing/midi_parser.py

import pretty_midi
import numpy as np
from tqdm import tqdm
import os
import pickle

def get_sequences_from_midi(midi_path: str, seq_length: int = 50):
    """
    Parses a single MIDI file and creates note sequences.

    Args:
        midi_path (str): Path to the MIDI file.
        seq_length (int): The length of the input sequences.

    Returns:
        tuple: A tuple containing lists of input sequences and output notes.
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        notes = []
        for instrument in pm.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    notes.append(note.pitch)

        if len(notes) < seq_length + 1:
            return [], []

        network_input = []
        network_output = []

        for i in range(0, len(notes) - seq_length, 1):
            sequence_in = notes[i:i + seq_length]
            sequence_out = notes[i + seq_length]
            network_input.append(sequence_in)
            network_output.append(sequence_out)

        return network_input, network_output

    except Exception as e:
        print(f"Could not process {midi_path}: {e}")
        return [], []

def prepare_sequences_for_training(data_folder: str, output_file: str, seq_length: int = 50):
    """
    Processes all MIDI files in a folder and saves the sequences.

    Args:
        data_folder (str): The folder containing MIDI files.
        output_file (str): The path to save the processed sequences.
        seq_length (int): The length of the input sequences.
    """
    all_inputs = []
    all_outputs = []

    midi_files = [os.path.join(data_folder, f) for f in os.listdir(data_folder) if f.endswith(('.mid', '.midi'))]

    for file in tqdm(midi_files, desc="Processing MIDI files"):
        inputs, outputs = get_sequences_from_midi(file, seq_length)
        all_inputs.extend(inputs)
        all_outputs.extend(outputs)

    # Get the set of unique pitches (the vocabulary)
    # Get all unique pitches from both inputs and outputs to build the vocabulary
    all_notes = [note for seq in all_inputs for note in seq] + all_outputs
    pitchnames = sorted(list(set(all_notes)))
    pitch_to_int = dict((pitch, number) for number, pitch in enumerate(pitchnames))

    # Convert notes to integers
    for i in range(len(all_inputs)):
        all_inputs[i] = [pitch_to_int[p] for p in all_inputs[i]]
        all_outputs[i] = pitch_to_int[all_outputs[i]]

    # Reshape for the model
    n_patterns = len(all_inputs)
    n_vocab = len(pitchnames)

    network_input = np.reshape(all_inputs, (n_patterns, seq_length, 1))
    # Normalize input
    network_input = network_input / float(n_vocab)
    # One-hot encode the output
    from tensorflow.keras.utils import to_categorical
    network_output = to_categorical(all_outputs, num_classes=n_vocab)

    with open(output_file, 'wb') as f:
        pickle.dump((network_input, network_output, pitchnames), f)

    print(f"Processed sequences saved to {output_file}")