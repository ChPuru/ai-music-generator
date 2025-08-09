# src/models/neural_composer.py

import numpy as np
import pretty_midi
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
import pickle

class NeuralComposer:
    def __init__(self, model_path: str, data_info_path: str):
        self.model = load_model(model_path)
        with open(data_info_path, 'rb') as f:
            _, _, self.pitchnames = pickle.load(f)
        self.n_vocab = len(self.pitchnames)
        self.int_to_pitch = dict((number, pitch) for number, pitch in enumerate(self.pitchnames))

    def generate(self, seed_pattern, length: int = 500) -> pretty_midi.PrettyMIDI:
        """
        Generates a sequence of notes using the trained model.

        Args:
            seed_pattern (list): A sequence of notes to start the generation.
            length (int): The number of notes to generate.

        Returns:
            pretty_midi.PrettyMIDI: The generated MIDI object.
        """
        prediction_output = []
        pattern = seed_pattern

        for _ in range(length):
            prediction_input = np.reshape(pattern, (1, len(pattern), 1))
            prediction_input = prediction_input / float(self.n_vocab)

            prediction = self.model.predict(prediction_input, verbose=0)

            index = np.argmax(prediction)
            result = self.int_to_pitch[index]
            prediction_output.append(result)

            pattern.append(index)
            pattern = pattern[1:len(pattern)]

        # Convert prediction to MIDI
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)
        start_time = 0.0
        for pitch_val in prediction_output:
            note = pretty_midi.Note(
                velocity=100,
                pitch=int(pitch_val),
                start=start_time,
                end=start_time + 0.5
            )
            instrument.notes.append(note)
            start_time += 0.5

        midi.instruments.append(instrument)
        return midi

def create_network(n_vocab: int, seq_length: int):
    """
    Creates the LSTM model architecture.
    """
    model = Sequential()
    model.add(LSTM(
        512,
        input_shape=(seq_length, 1),
        recurrent_dropout=0.3,
        return_sequences=True
    ))
    model.add(LSTM(512, return_sequences=True, recurrent_dropout=0.3,))
    model.add(LSTM(512))
    model.add(Dropout(0.3))
    model.add(Dense(256))
    model.add(Activation('relu'))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

