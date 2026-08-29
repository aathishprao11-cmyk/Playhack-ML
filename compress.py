import pandas as pd
import os

# Define the folders from your workspace
folders = ['train data set', 'test datatset']

# The massive files that need compressing
files_to_compress = [
    'hourlyCalories_merged.csv',
    'hourlyHeartrate_merged.csv',
    'hourlyIntensities_merged.csv',
    'hourlySteps_merged.csv'
]

print("Starting compression...")

for folder in folders:
    for file_name in files_to_compress:
        file_path = os.path.join(folder, file_name)
        
        # Check if the file exists in this specific folder before compressing
        if os.path.exists(file_path):
            print(f"Reading {file_path}...")
            df = pd.read_csv(file_path)
            
            # Save it as a compressed gzip file
            compressed_path = file_path + '.gz'
            df.to_csv(compressed_path, compression='gzip', index=False)
            print(f"Successfully compressed to {compressed_path}")

print("All large files have been compressed!")