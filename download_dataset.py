import kagglehub
import os
import shutil

def download_and_extract_dataset(kaggle_path, destination_dir):
    print(f"Downloading dataset: {kaggle_path}")
    path = kagglehub.dataset_download(kaggle_path)
    print(f"Path to downloaded files: {path}")

    os.makedirs(destination_dir, exist_ok=True)

    for item in os.listdir(path):
        source_item = os.path.join(path, item)
        destination_item = os.path.join(destination_dir, item)
        if os.path.isdir(source_item):
            shutil.copytree(source_item, destination_item, dirs_exist_ok=True)
        else:
            shutil.copy2(source_item, destination_item)
    print(f"Dataset moved to: {destination_dir}")

if __name__ == "__main__":
    # Download and extract the first dataset
    download_and_extract_dataset("mohammedabdeldayem/scenefake", "dataset")

    # Download and extract the second dataset
    download_and_extract_dataset("kambingbersayaphitam/speech-dataset-of-human-and-ai-generated-voices", "dataset_kambing")
