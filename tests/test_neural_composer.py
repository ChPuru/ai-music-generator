# tests/test_neural_composer.py
import sys
import unittest
import os
import numpy as np
import pickle
import pretty_midi
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Activation
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.neural_composer import NeuralComposer

class TestNeuralComposer(unittest.TestCase):

    def setUp(self):
        """Set up a dummy model and data for testing."""
        self.test_dir = 'tests/test_model_data'
        os.makedirs(self.test_dir, exist_ok=True)

        self.model_path = os.path.join(self.test_dir, 'dummy_model.keras')
        self.data_info_path = os.path.join(self.test_dir, 'dummy_data.pkl')

        # --- Create a dummy model ---
        n_vocab = 10
        seq_length = 5
        
        # A minimal functional model for testing purposes
        input_layer = Input(shape=(seq_length, 1))
        lstm_layer = LSTM(10)(input_layer)
        output_layer = Dense(n_vocab, activation='softmax')(lstm_layer)
        
        dummy_model = Model(inputs=input_layer, outputs=output_layer)
        dummy_model.compile(loss='categorical_crossentropy', optimizer='adam')
        dummy_model.save(self.model_path)

        # --- Create dummy data info ---
        pitchnames = list(range(50, 60)) # e.g., 10 unique pitches
        dummy_input = np.random.randint(0, n_vocab, size=(100, seq_length, 1))
        dummy_output = np.random.randint(0, n_vocab, size=(100, n_vocab))
        
        with open(self.data_info_path, 'wb') as f:
            pickle.dump((dummy_input, dummy_output, pitchnames), f)

    def test_init_and_generate(self):
        """Test that the NeuralComposer initializes and generates a MIDI file."""
        # Initialize the composer
        composer = NeuralComposer(model_path=self.model_path, data_info_path=self.data_info_path)
        self.assertIsNotNone(composer.model)
        self.assertEqual(len(composer.pitchnames), 10)

        # Create a valid seed pattern
        seed_pattern = list(np.random.randint(0, 10, size=5))
        
        # Generate music
        generated_midi = composer.generate(seed_pattern, length=20)

        # Check the output
        self.assertIsInstance(generated_midi, pretty_midi.PrettyMIDI)
        self.assertEqual(len(generated_midi.instruments), 1)
        self.assertEqual(len(generated_midi.instruments[0].notes), 20)

    def tearDown(self):
        """Clean up dummy files."""
        import shutil
        shutil.rmtree(self.test_dir)

if __name__ == '__main__':
    unittest.main()
