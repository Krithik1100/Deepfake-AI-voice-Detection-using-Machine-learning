import librosa
import numpy as np

def extract_mfcc_features(audio_path, n_mfcc=13, n_fft=2048, hop_length=512):
    try:
        audio_data, sr = librosa.load(audio_path, sr=None)
    except Exception as e:
        print(f"Error loading audio file {audio_path}: {e}")
        return None

    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=n_mfcc,
                                 n_fft=n_fft, hop_length=hop_length)
    return np.mean(mfccs.T, axis=0)

if __name__ == "__main__":
    # Example usage (you might need to provide a valid audio file path)
    # For example, if you have a file named 'deepfake_audio/FurqanAIClone.wav'
    audio_file = "deepfake_audio/FurqanAIClone.wav"
    mfcc_vector = extract_mfcc_features(audio_file)
    if mfcc_vector is not None:
        print(f"MFCC features for {audio_file}:\n{mfcc_vector}")
    else:
        print(f"Failed to extract MFCC features for {audio_file}")
