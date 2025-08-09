# src/models/rule_based_composer.py

import pretty_midi
import random

class RuleBasedComposer:
    """
    A composer that generates music based on a predefined set of rules
    linked to emotional or structural prompts.
    """
    def __init__(self, prompt: str):
        """
        Initializes the composer with a user prompt.

        Args:
            prompt (str): A string describing the desired music (e.g., "sad piano").
        """
        self.prompt = prompt.lower()
        self.midi = pretty_midi.PrettyMIDI()
        # Default to a Grand Piano. Rules can override this.
        self.instrument = pretty_midi.Instrument(program=0)

    def generate(self) -> pretty_midi.PrettyMIDI:
        """
        Selects and runs the appropriate generation rule based on keywords in the prompt.
        This acts as a simple parser and router.

        Returns:
            pretty_midi.PrettyMIDI: The generated MIDI object.
        """
        # --- Rule Routing ---
        # The order matters. More specific rules should come first.
        if 'angry' in self.prompt and 'jazz' in self.prompt:
            self._generate_angry_jazz()
        elif 'lonely' in self.prompt or 'hacker' in self.prompt:
            self._generate_hacker_theme()
        elif 'upbeat' in self.prompt and ('game' in self.prompt or 'chiptune' in self.prompt):
            self._generate_upbeat_chiptune()
        elif 'sad' in self.prompt or 'lonely' in self.prompt:
            self._generate_sad_melody()
        else:
            # If no specific rule is matched, fall back to a default.
            print("Prompt not recognized by rule-based system. Generating a simple melody.")
            self._generate_simple_melody()

        self.midi.instruments.append(self.instrument)
        return self.midi

    # --- Musical Generation Rules ---

    def _generate_sad_melody(self):
        """Rule for a sad melody: Minor key, slow tempo, simple rhythm, soft dynamics."""
        print("Applying rule: Sad Melody")
        # Use C Minor scale for a classic sad feel
        key_pitches = [48, 50, 51, 53, 55, 56, 58] # C3, D3, Eb3, F3, G3, Ab3, Bb3
        self.midi.estimate_tempo = 80.0
        start_time = 0.0

        for _ in range(24): # Generate 24 notes
            pitch = random.choice(key_pitches)
            # Use longer notes to create a feeling of space and melancholy
            duration = random.choice([0.5, 0.5, 1.0, 1.5])
            # Softer notes (lower velocity) are less aggressive
            velocity = random.randint(45, 65)
            
            note = pretty_midi.Note(
                velocity=velocity, pitch=pitch, start=start_time, end=start_time + duration
            )
            self.instrument.notes.append(note)
            start_time += duration

    def _generate_angry_jazz(self):
        """Rule for angry jazz: Fast tempo, complex/dissonant harmony, syncopated rhythm."""
        print("Applying rule: Angry Jazz")
        # Use a more dissonant, bluesy scale (C Minor Blues)
        key_pitches = [60, 63, 65, 66, 67, 70] # C4, Eb4, F4, F#4, G4, Bb4
        self.midi.estimate_tempo = 190.0
        self.instrument.program = 1 # Acoustic Grand Piano
        start_time = 0.0

        for _ in range(64): # More notes for a denser feel
            pitch = random.choice(key_pitches)
            # Use short, punchy notes
            duration = random.choice([0.1, 0.15, 0.2])
            # Loud, aggressive dynamics
            velocity = random.randint(100, 127)

            note = pretty_midi.Note(
                velocity=velocity, pitch=pitch, start=start_time, end=start_time + duration
            )
            self.instrument.notes.append(note)
            # Irregular start times create syncopation
            start_time += random.choice([0.125, 0.25, 0.375])

    def _generate_hacker_theme(self):
        """Rule for a lonely hacker theme: Minor key, arpeggiated, synth lead, odd time signature."""
        print("Applying rule: Hacker Theme")
        # Use A Minor scale, a common key for electronic music
        key_pitches = [57, 59, 60, 62, 64, 65, 67] # A3, B3, C4, D4, E4, F4, G4
        # A simple arpeggio pattern (root, third, fifth, seventh)
        arpeggio_indices = [0, 2, 4, 6] 
        self.midi.estimate_tempo = 110.0
        # Use a classic synth lead sound (program 81 = Lead 1 (square))
        self.instrument.program = 80
        start_time = 0.0
        # A 5/4 time signature makes it feel slightly unnatural and tense
        time_signature = (5, 4)
        beat_duration = 60.0 / self.midi.estimate_tempo

        for _ in range(8): # 8 measures of 5/4
            # 10 eighth notes per measure
            for i in range(10): 
                note_index = arpeggio_indices[i % len(arpeggio_indices)]
                pitch = key_pitches[note_index]
                note = pretty_midi.Note(
                    velocity=85, pitch=pitch, start=start_time, end=start_time + beat_duration / 2
                )
                self.instrument.notes.append(note)
                start_time += beat_duration / 2 # Move forward by an eighth note

    def _generate_upbeat_chiptune(self):
        """Rule for an upbeat video game theme: Major key, fast tempo, square wave, bouncy rhythm."""
        print("Applying rule: Upbeat Chiptune")
        # Use C Major pentatonic scale for a simple, happy, open sound
        key_pitches = [60, 62, 64, 67, 69] # C4, D4, E4, G4, A4
        self.midi.estimate_tempo = 160.0
        # Use a pulse wave sound common in chiptunes (program 82 = Lead 2 (sawtooth))
        self.instrument.program = 81 
        start_time = 0.0
        
        # Create a "bouncy" rhythmic pattern (e.g., two eighths, quarter, two eighths, quarter)
        rhythm_pattern = [0.25, 0.25, 0.5, 0.25, 0.25, 0.5] # In seconds
        
        for _ in range(16): # 16 repetitions of the pattern
            # Create a simple melodic contour
            pitch = random.choice(key_pitches)
            duration = random.choice(rhythm_pattern)
            
            note = pretty_midi.Note(
                velocity=100, pitch=pitch, start=start_time, end=start_time + duration
            )
            self.instrument.notes.append(note)
            start_time += duration

    def _generate_simple_melody(self):
        """A default fallback melody if no other rule is matched."""
        print("Applying rule: Simple Melody (Default Fallback)")
        key_pitches = [60, 62, 64, 65, 67, 69, 71] # C Major Scale
        self.midi.estimate_tempo = 120.0
        start_time = 0.0

        for _ in range(16):
            pitch = random.choice(key_pitches)
            duration = 0.5
            note = pretty_midi.Note(
                velocity=90, pitch=pitch, start=start_time, end=start_time + duration
            )
            self.instrument.notes.append(note)
            start_time += duration