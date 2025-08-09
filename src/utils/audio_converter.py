import pretty_midi
import fluidsynth
import numpy as np
import os
import soundfile as sf 


def midi_to_audio(midi_path: str, soundfont_path: str, output_path: str):
    """
    Converts a MIDI file to a WAV file using FluidSynth with low-level control.

    Args:
        midi_path (str): Path to the input MIDI file.
        soundfont_path (str): Path to the SoundFont (.sf2) file.
        output_path (str): Path to save the output WAV file.
    """
    if not os.path.exists(soundfont_path):
        raise FileNotFoundError(f"SoundFont file not found at {soundfont_path}")
    if not os.path.exists(midi_path):
        raise FileNotFoundError(f"MIDI file not found at {midi_path}")

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Load the MIDI file
        pm = pretty_midi.PrettyMIDI(midi_path)

        # Initialize FluidSynth
        fs = fluidsynth.Synth(samplerate=44100)
        fs.start(driver="alsa" if os.name != "nt" else "dsound")  # Adjust driver based on OS

        # Load the SoundFont
        sfid = fs.sfload(soundfont_path)

        # Assign the SoundFont to each instrument
        for i, instrument in enumerate(pm.instruments):
            fs.program_select(i, sfid, instrument.program // 128, instrument.program % 128)

        # Render audio manually from the MIDI events
        # Convert PrettyMIDI into a byte buffer for FluidSynth
        midi_data = pm.fluidsynth(fs=44100, sf2_path=soundfont_path)

        # midi_data is a NumPy array (float32), so save to WAV
        sf.write(output_path, midi_data, 44100)

        print(f"✅ Successfully converted '{midi_path}' → '{output_path}'")

    except Exception as e:
        print(f"❌ Error during conversion: {e}")

    finally:
        if 'fs' in locals():
            fs.delete()
