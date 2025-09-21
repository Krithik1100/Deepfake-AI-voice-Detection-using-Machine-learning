import sys
from program7_audio_inference import analyze_audio # Assuming program7 is in the same directory

def run_cli_inference():
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
        print(f"Analyzing audio file: {audio_path}")
        result = analyze_audio(audio_path)
        print(f"Prediction: {result}")
    else:
        audio_path = input("Enter .wav file path for CLI analysis: ")
        if audio_path:
            result = analyze_audio(audio_path)
            print(f"Prediction for {audio_path}: {result}")
        else:
            print("No audio file path provided.")

if __name__ == "__main__":
    print("--- Deepfake Audio Detection Deployment ---")
    print("\nTo run the Flask web application, execute: python program6_flask_app.py")
    print("Then open your browser to http://127.0.0.1:5000/")
    print("\n--- Command-line Audio Inference ---")
    print("You can provide an audio file path as an argument or enter it when prompted.")
    print("Example: python program8_deployment_cli.py deepfake_audio/FurqanAIClone.wav")
    run_cli_inference()
