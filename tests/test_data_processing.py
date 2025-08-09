# tests/test_data_processing.py
import sys
import os
import unittest
import pretty_midi
import numpy as np
import pickle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_processing.midi_parser import get_sequences_from_midi, prepare_sequences_for_training

class TestDataProcessing(unittest.TestCase):

    def setUp(self):
        """Set up a dummy MIDI file for testing."""
        self.test_dir = 'tests/test_data'
        self.midi_path = os.path.join(self.test_dir, 'sample.mid')
        os.makedirs(self.test_dir, exist_ok=True)

        # Create a simple MIDI file with a C major scale
        pm = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)
        pitches = [60, 62, 64, 65, 67, 69, 71, 72] # C4 to C5
        start_time = 0.0
        for pitch in pitches:
            note = pretty_midi.Note(velocity=100, pitch=pitch, start=start_time, end=start_time + 0.5)
            instrument.notes.append(note)
            start_time += 0.5
        pm.instruments.append(instrument)
        pm.write(self.midi_path)

    def test_get_sequences_from_midi(self):
        """Test that sequences are correctly extracted from a MIDI file."""
        inputs, outputs = get_sequences_from_midi(self.midi_path, seq_length=4)
        self.assertEqual(len(inputs), 4) # Should get 4 sequences from 8 notes
        self.assertEqual(len(outputs), 4)
        self.assertEqual(inputs[0], [60, 62, 64, 65]) # First sequence
        self.assertEqual(outputs[0], 67) # First target note

    def test_prepare_sequences_for_training(self):
        """Test the full data preparation pipeline."""
        output_file = os.path.join(self.test_dir, 'test_sequences.pkl')
        prepare_sequences_for_training(self.test_dir, output_file, seq_length=4)
        
        self.assertTrue(os.path.exists(output_file))
        with open(output_file, 'rb') as f:
            network_input, network_output, pitchnames = pickle.load(f)
        
        self.assertEqual(network_input.shape[0], 4) # 4 patterns
        self.assertEqual(network_input.shape[1], 4) # Sequence length
        self.assertEqual(network_output.shape[1], 8) # n_vocab is 8 unique notes

    def tearDown(self):
        """Clean up dummy files."""
        import shutil
        shutil.rmtree(self.test_dir)

if __name__ == '__main__':
    unittest.main()