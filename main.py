import os
import glob
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV # Import GridSearchCV
import joblib

def extract_mfcc_features(audio_path, n_mfcc=40, n_fft=2048, hop_length=512):
    try:
        audio_data, sr = librosa.load(audio_path, sr=None)
    except Exception as e:
        print(f"Error loading audio file {audio_path}: {e}")
        return None

    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    
    # Calculate delta and delta-delta MFCCs
    delta_mfccs = librosa.feature.delta(mfccs)
    delta2_mfccs = librosa.feature.delta(mfccs, order=2)
    
    # Concatenate all features and take the mean across time
    all_features = np.concatenate((mfccs, delta_mfccs, delta2_mfccs))
    return np.mean(all_features.T, axis=0)

def create_dataset(directory, label):
    X, y = [], []
    audio_files = glob.glob(os.path.join(directory, "*.wav"))
    for audio_path in audio_files:
        mfcc_features = extract_mfcc_features(audio_path)
        if mfcc_features is not None:
            X.append(mfcc_features)
            y.append(label)
        else:
            print(f"Skipping audio file {audio_path}")

    print("Number of samples in", directory, ":", len(X))
    print("Filenames in", directory, ":", [os.path.basename(path) for path in audio_files])
    return X, y


def train_model(X, y):
    unique_classes = np.unique(y)
    print("Unique classes in y_train:", unique_classes)

    if len(unique_classes) < 2:
        raise ValueError("Atleast 2 set is required to train")

    print("Size of X:", X.shape)
    print("Size of y:", y.shape)

    class_counts = np.bincount(y)
    if np.min(class_counts) < 2:
        print("Combining both classes into one for training")
        X_train, y_train = X, y
        X_test, y_test = None, None
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        print("Size of X_train:", X_train.shape)
        print("Size of X_test:", X_test.shape)
        print("Size of y_train:", y_train.shape)
        print("Size of y_test:", y_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)

        # Define parameter grid for GridSearchCV (reduced for faster training)
        param_grid = {
            'C': [0.1, 1, 10],
            'gamma': [1e-3, 1e-2, 0.1],
            'kernel': ['rbf']
        }
        
        # Initialize GridSearchCV
        grid_search = GridSearchCV(SVC(random_state=42), param_grid, refit=True, verbose=0, cv=5)
        grid_search.fit(X_train_scaled, y_train)
        
        svm_classifier = grid_search.best_estimator_ # Use the best estimator from GridSearchCV
        print("Best parameters found by GridSearchCV:", grid_search.best_params_)
        
        y_pred = svm_classifier.predict(X_test_scaled)

        y_pred = svm_classifier.predict(X_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)
        confusion_mtx = confusion_matrix(y_test, y_pred)

        print("Accuracy:", accuracy)
        print("Confusion Matrix:")
        print(confusion_mtx)
    else:
        print("Insufficient samples for stratified splitting. Combine both classes into one for training.")
        print("Train on all available data.")

        # Define parameter grid for GridSearchCV (reduced for faster training)
        param_grid = {
            'C': [0.1, 1, 10],
            'gamma': [1e-3, 1e-2, 0.1],
            'kernel': ['rbf']
        }
        
        # Initialize GridSearchCV
        grid_search = GridSearchCV(SVC(random_state=42), param_grid, refit=True, verbose=0, cv=5)
        grid_search.fit(X_train_scaled, y_train)
        
        svm_classifier = grid_search.best_estimator_ # Use the best estimator from GridSearchCV
        print("Best parameters found by GridSearchCV:", grid_search.best_params_)

    # Save the trained SVM model and scaler
    model_filename = "svm_model.pkl"
    scaler_filename = "scaler.pkl"
    joblib.dump(svm_classifier, model_filename)
    joblib.dump(scaler, scaler_filename)

def evaluate_model(X_eval, y_eval):
    model_filename = "svm_model.pkl"
    scaler_filename = "scaler.pkl"
    svm_classifier = joblib.load(model_filename)
    scaler = joblib.load(scaler_filename)

    X_eval_scaled = scaler.transform(X_eval)
    y_pred = svm_classifier.predict(X_eval_scaled)

    accuracy = accuracy_score(y_eval, y_pred)
    confusion_mtx = confusion_matrix(y_eval, y_pred)

    print("Evaluation Accuracy:", accuracy)
    print("Evaluation Confusion Matrix:")
    print(confusion_mtx)

def analyze_audio(input_audio_path):
    model_filename = "svm_model.pkl"
    scaler_filename = "scaler.pkl"
    svm_classifier = joblib.load(model_filename)
    scaler = joblib.load(scaler_filename)

    if not os.path.exists(input_audio_path):
        print("Error: The specified file does not exist.")
        return
    elif not input_audio_path.lower().endswith(".wav"):
        print("Error: The specified file is not a .wav file.")
        return

    mfcc_features = extract_mfcc_features(input_audio_path)

    if mfcc_features is not None:
        mfcc_features_scaled = scaler.transform(mfcc_features.reshape(1, -1))
        prediction = svm_classifier.predict(mfcc_features_scaled)
        if prediction[0] == 0:
            print("The input audio is classified as genuine.")
        else:
            print("The input audio is classified as deepfake.")
    else:
        print("Error: Unable to process the input audio.")

def main():
    # Combine training and development datasets
    train_genuine_dir = "dataset/train/real"
    train_deepfake_dir = "dataset/train/fake"
    dev_genuine_dir = "dataset/dev/real"
    dev_deepfake_dir = "dataset/dev/fake"
    eval_genuine_dir = "dataset/eval/real"
    eval_deepfake_dir = "dataset/eval/fake"

    kambing_genuine_dir = "dataset_kambing/Real/Real"
    kambing_deepfake_dir = "dataset_kambing/Fake/Fake"

    print("Creating training dataset...")
    X_train_genuine, y_train_genuine = create_dataset(train_genuine_dir, label=0)
    X_train_deepfake, y_train_deepfake = create_dataset(train_deepfake_dir, label=1)
    X_dev_genuine, y_dev_genuine = create_dataset(dev_genuine_dir, label=0)
    X_dev_deepfake, y_dev_deepfake = create_dataset(dev_deepfake_dir, label=1)
    X_kambing_genuine, y_kambing_genuine = create_dataset(kambing_genuine_dir, label=0)
    X_kambing_deepfake, y_kambing_deepfake = create_dataset(kambing_deepfake_dir, label=1)


    X_train = np.vstack((X_train_genuine, X_train_deepfake, X_dev_genuine, X_dev_deepfake, X_kambing_genuine, X_kambing_deepfake))
    y_train = np.hstack((y_train_genuine, y_train_deepfake, y_dev_genuine, y_dev_deepfake, y_kambing_genuine, y_kambing_deepfake))

    print("\nTraining model...")
    train_model(X_train, y_train)

    print("\nCreating evaluation dataset...")
    X_eval_genuine, y_eval_genuine = create_dataset(eval_genuine_dir, label=0)
    X_eval_deepfake, y_eval_deepfake = create_dataset(eval_deepfake_dir, label=1)

    X_eval = np.vstack((X_eval_genuine, X_eval_deepfake))
    y_eval = np.hstack((y_eval_genuine, y_eval_deepfake))

    print("\nEvaluating model on evaluation set...")
    evaluate_model(X_eval, y_eval)

if __name__ == "__main__":
    main()

    user_input_file = input("Enter the path of the .wav file to analyze: ")
    analyze_audio(user_input_file)
