import joblib
import numpy as np
from program1_mfcc_extraction import extract_mfcc_features # Assuming program1 is in the same directory

def analyze_audio(input_audio_path):
    try:
        svm_classifier = joblib.load("svm_model.pkl")
        scaler = joblib.load("scaler.pkl")
    except FileNotFoundError:
        return "Error: svm_model.pkl or scaler.pkl not found. Please run program5_model_saving.py first."
    except Exception as e:
        return f"Error loading model or scaler: {e}"

    mfcc_features = extract_mfcc_features(input_audio_path)
    if mfcc_features is not None:
        try:
            features_scaled = scaler.transform(mfcc_features.reshape(1, -1))
            prediction = svm_classifier.predict(features_scaled)
            return "Genuine" if prediction[0] == 0 else "Deepfake"
        except Exception as e:
            return f"Error during prediction: {e}"
    else:
        return "Error: Unable to process audio."

if __name__ == "__main__":
    # Example usage (you might need to provide a valid audio file path)
    # For example, if you have a file named 'toanalyze/totest1.wav'
    audio_path = input("Enter .wav file path: ")
    if audio_path:
        result = analyze_audio(audio_path)
        print(f"Prediction for {audio_path}: {result}")
    else:
        print("No audio file path provided.")
