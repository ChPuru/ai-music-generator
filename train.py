# train.py

import os
import argparse
import pickle
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from src.data_processing.midi_parser import prepare_sequences_for_training
from src.models.neural_composer import create_network

def train_network(data_path, model_save_path, epochs=100, batch_size=64):
    """
    Train the LSTM network.

    Args:
        data_path (str): Path to the processed data pickle file.
        model_save_path (str): Path to save the trained model weights.
        epochs (int): Number of training epochs.
        batch_size (int): Training batch size.
    """
    # Load the prepared sequences
    with open(data_path, 'rb') as f:
        network_input, network_output, pitchnames = pickle.load(f)

    n_vocab = len(pitchnames)
    seq_length = network_input.shape[1]

    # Create the model
    model = create_network(n_vocab, seq_length)

    print("--- Model Summary ---")
    model.summary()
    print("---------------------")
    print(f"Starting training with {len(network_input)} samples...")

    # Define callbacks for training
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(model_save_path, 'weights-improvement-{epoch:02d}-{loss:.4f}.keras'),
        monitor='loss',
        verbose=0,
        save_best_only=True,
        mode='min'
    )
    early_stopping = EarlyStopping(
        monitor='loss',
        patience=5,
        verbose=1,
        restore_best_weights=True
    )

    callbacks_list = [checkpoint, early_stopping]

    # Train the model
    model.fit(
        network_input,
        network_output,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_list
    )

    # Save the final model
    final_model_path = os.path.join(model_save_path, 'neural_composer_final.keras')
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the Neural Music Composer")
    parser.add_argument('--data_dir', type=str, required=True, help="Directory with raw MIDI files (e.g., 'data/raw/bach_chorales').")
    parser.add_argument('--processed_data_path', type=str, required=True, help="Path to save the processed sequence data (e.g., 'trained_models/bach_sequences.pkl').")
    parser.add_argument('--model_save_dir', type=str, required=True, help="Directory to save the trained models (e.g., 'trained_models/').")
    parser.add_argument('--epochs', type=int, default=100, help="Number of epochs to train for.")
    parser.add_argument('--batch_size', type=int, default=64, help="Training batch size.")

    args = parser.parse_args()

    # Ensure output directories exist
    os.makedirs(os.path.dirname(args.processed_data_path), exist_ok=True)
    os.makedirs(args.model_save_dir, exist_ok=True)
    
    # Step 1: Process the raw MIDI data
    print("Step 1: Preparing sequences from MIDI files...")
    prepare_sequences_for_training(args.data_dir, args.processed_data_path)
    print("---" * 10)

    # Step 2: Train the network
    print("Step 2: Starting network training...")
    train_network(args.processed_data_path, args.model_save_dir, args.epochs, args.batch_size)
    print("---" * 10)
    print("Training complete.")