import glob
import os
import numpy as np
from program1_mfcc_extraction import extract_mfcc_features # Assuming program1 is in the same directory

def create_dataset(directory, label):
    X, y = [], []
    audio_files = glob.glob(os.path.join(directory, "*.wav"))
    for audio_path in audio_files:
        mfcc_features = extract_mfcc_features(audio_path)
        if mfcc_features is not None:
            X.append(mfcc_features)
            y.append(label)
        else:
            print(f"Skipping {audio_path}")
    print("Samples in", directory, ":", len(X))
    print("Filenames:", [os.path.basename(path) for path in audio_files])
    return np.array(X), np.array(y) # Convert to numpy arrays for consistency

if __name__ == "__main__":
    # Example usage
    # Ensure you have 'real_audio' and 'deepfake_audio' directories with .wav files
    X_genuine, y_genuine = create_dataset("real_audio", label=0)
    X_deepfake, y_deepfake = create_dataset("deepfake_audio", label=1)

    print("\nGenuine Dataset:")
    print("Features shape:", X_genuine.shape)
    print("Labels shape:", y_genuine.shape)

    print("\nDeepfake Dataset:")
    print("Features shape:", X_deepfake.shape)
    print("Labels shape:", y_deepfake.shape)
