# src/generation/main.py

import argparse
import os
import random
import numpy as np
import pickle

from src.models.rule_based_composer import RuleBasedComposer
from src.models.neural_composer import NeuralComposer
from src.utils.audio_converter import midi_to_audio

def main():
    parser = argparse.ArgumentParser(description="AI Music Generation Engine")
    parser.add_argument('--prompt', type=str, required=True, help="Emotional or structural prompt for the music.")
    parser.add_argument('--output_path', type=str, required=True, help="Base path for output files (e.g., 'generated/my_song').")
    parser.add_argument('--soundfont_path', type=str, required=True, help="Path to your .sf2 SoundFont file.")
    parser.add_argument('--model_type', type=str, default='rule-based', choices=['rule-based', 'neural'], help="The type of model to use for generation.")
    parser.add_argument('--model_path', type=str, help="Path to the trained neural network model (.h5 file).")
    parser.add_argument('--data_info_path', type=str, help="Path to the processed data info file for the neural network (.pkl file).")

    args = parser.parse_args()

    midi_output_path = args.output_path + ".mid"
    audio_output_path = args.output_path + ".wav"

    if args.model_type == 'rule-based':
        composer = RuleBasedComposer(prompt=args.prompt)
        generated_midi = composer.generate()
        print(f"Generated music using rule-based system for prompt: '{args.prompt}'")
    else: # neural
        if not args.model_path or not args.data_info_path:
            print("Error: For neural generation, --model_path and --data_info_path are required.")
            return

        composer = NeuralComposer(model_path=args.model_path, data_info_path=args.data_info_path)
        
        with open(args.data_info_path, 'rb') as f:
            network_input, _, _ = pickle.load(f)
        
        start = np.random.randint(0, len(network_input)-1)
        seed_pattern = list(network_input[start].flatten()) # Flatten to a simple list of integers

        print("Generating music with the neural composer...")
        generated_midi = composer.generate(seed_pattern)
        print(f"Generated music using neural network.")

    # Save the generated MIDI file
    os.makedirs(os.path.dirname(midi_output_path), exist_ok=True)
    generated_midi.write(midi_output_path)
    print(f"MIDI file saved to {midi_output_path}")

    # Convert to audio
    midi_to_audio(midi_output_path, args.soundfont_path, audio_output_path)

if __name__ == '__main__':
    main()