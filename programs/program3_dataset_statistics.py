import numpy as np
from program2_dataset_creation import create_dataset # Assuming program2 is in the same directory

if __name__ == "__main__":
    # Create datasets
    X_genuine, y_genuine = create_dataset("real_audio", label=0)
    X_deepfake, y_deepfake = create_dataset("deepfake_audio", label=1)

    # Compute and print statistics
    if len(X_genuine) > 0:
        print("\nMean MFCC (genuine):", np.mean(X_genuine, axis=0))
        print("Std MFCC (genuine):", np.std(X_genuine, axis=0))
    else:
        print("\nNo genuine audio samples found to compute statistics.")

    if len(X_deepfake) > 0:
        print("Mean MFCC (deepfake):", np.mean(X_deepfake, axis=0))
        print("Std MFCC (deepfake):", np.std(X_deepfake, axis=0))
    else:
        print("No deepfake audio samples found to compute statistics.")

def print_dataset_statistics(X_genuine, X_deepfake):
    if len(X_genuine) > 0:
        print("\nMean MFCC (genuine):", np.mean(X_genuine, axis=0))
        print("Std MFCC (genuine):", np.std(X_genuine, axis=0))
    else:
        print("\nNo genuine audio samples found to compute statistics.")

    if len(X_deepfake) > 0:
        print("Mean MFCC (deepfake):", np.mean(X_deepfake, axis=0))
        print("Std MFCC (deepfake):", np.std(X_deepfake, axis=0))
    else:
        print("No deepfake audio samples found to compute statistics.")
