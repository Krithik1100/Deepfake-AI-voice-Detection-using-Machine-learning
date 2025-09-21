from flask import Flask, request, render_template
import joblib
import os
from program1_mfcc_extraction import extract_mfcc_features # Assuming program1 is in the same directory

app = Flask(__name__)

# Load the trained model and scaler
try:
    svm_classifier = joblib.load("svm_model.pkl")
    scaler = joblib.load("scaler.pkl")
except FileNotFoundError:
    print("Error: svm_model.pkl or scaler.pkl not found. Please run program5_model_saving.py first.")
    svm_classifier = None
    scaler = None

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if 'audio_file' not in request.files:
            return render_template("index.html", result="No file part")
        
        audio_file = request.files['audio_file']
        if audio_file.filename == '':
            return render_template("index.html", result="No selected file")
        
        if audio_file and svm_classifier and scaler:
            # Save the uploaded file temporarily
            filepath = os.path.join("uploads", audio_file.filename)
            os.makedirs("uploads", exist_ok=True)
            audio_file.save(filepath)

            # Analyze the audio
            mfcc_features = extract_mfcc_features(filepath)
            if mfcc_features is not None:
                features_scaled = scaler.transform(mfcc_features.reshape(1, -1))
                prediction = svm_classifier.predict(features_scaled)
                result = "Genuine" if prediction[0] == 0 else "Deepfake"
            else:
                result = "Error: Unable to process audio."
            
            # Clean up the temporary file
            os.remove(filepath)
        else:
            result = "Error: Model or scaler not loaded. Please check server logs."

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
