import librosa
import librosa.display
import matplotlib.pyplot as plt
import os

# Use an existing audio file from the project
audio_path = "deepfake_audio/FurqanAIClone.wav" 

# Check if the audio file exists
if not os.path.exists(audio_path):
    print(f"Error: Audio file not found at {audio_path}")
else:
    audio_data, sr = librosa.load(audio_path, sr=None)
    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)

    plt.figure(figsize=(8,4))
    librosa.display.specshow(mfccs, x_axis='time')
    plt.colorbar()
    plt.title('MFCC Heatmap')
    plt.tight_layout()
    
    output_filename = "mfcc_heatmap_sample.png"
    plt.savefig(output_filename)
    print(f"MFCC heatmap saved as {output_filename}")
    # plt.show() # Removed plt.show() as it would block execution in a script
