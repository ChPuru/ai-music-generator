# tests/test_rule_based_composer.py
import sys
import os
import unittest
import pretty_midi
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.rule_based_composer import RuleBasedComposer

class TestRuleBasedComposer(unittest.TestCase):

    def test_generation_for_known_prompt(self):
        """Test that a known prompt generates a non-empty MIDI object."""
        composer = RuleBasedComposer("a sad piano melody")
        midi = composer.generate()
        self.assertIsInstance(midi, pretty_midi.PrettyMIDI)
        self.assertGreater(len(midi.instruments), 0)
        self.assertGreater(len(midi.instruments[0].notes), 0)

    def test_generation_for_unknown_prompt(self):
        """Test that an unknown prompt falls back to the default melody."""
        composer = RuleBasedComposer("an upbeat orchestral fanfare") # Not a defined rule
        midi = composer.generate()
        self.assertIsInstance(midi, pretty_midi.PrettyMIDI)
        self.assertGreater(len(midi.instruments[0].notes), 0, "Fallback melody should not be empty")

if __name__ == '__main__':
    unittest.main()