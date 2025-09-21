import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from program2_dataset_creation import create_dataset # Assuming program2 is in the same directory

if __name__ == "__main__":
    # Create datasets
    X_genuine, y_genuine = create_dataset("real_audio", label=0)
    X_deepfake, y_deepfake = create_dataset("deepfake_audio", label=1)

    if len(X_genuine) == 0 or len(X_deepfake) == 0:
        print("Insufficient data to train the SVM. Please ensure 'real_audio' and 'deepfake_audio' directories contain .wav files.")
    else:
        # Combine datasets
        X = np.vstack((X_genuine, X_deepfake))
        y = np.hstack((y_genuine, y_deepfake))

        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train an SVM
        svm_classifier = SVC(kernel='linear', random_state=42)
        svm_classifier.fit(X_train_scaled, y_train)

        # Evaluate on the test set
        y_pred = svm_classifier.predict(X_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)
        confusion = confusion_matrix(y_test, y_pred)
        print("\nAccuracy:", accuracy)
        print("Confusion Matrix:\n", confusion)
