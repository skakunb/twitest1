import kagglehub
import os
import shutil

# Download latest version from Kaggle
path = kagglehub.dataset_download("jp797498e/twitter-entity-sentiment-analysis")

# Move into your data1/raw folder (optional but keeps structure clean)
target_dir = "data1/raw"
os.makedirs(target_dir, exist_ok=True)

# Move all files from downloaded directory to data1/raw
for file in os.listdir(path):
    full_path = os.path.join(path, file)
    if os.path.isfile(full_path):
        shutil.copy(full_path, os.path.join(target_dir, file))

print("✅ Dataset downloaded and copied to data1/raw/")
