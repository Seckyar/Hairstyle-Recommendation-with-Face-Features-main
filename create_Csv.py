"""
createTest.py
Automatically create CSV of test images and labels
from a folder structure: Test/<FaceShape>/*.jpg
"""

import csv
import os

test_dir = "Women/Test"  # root folder containing subfolders for each face shape
csv_path = "test_images_women.csv"
file_exists = os.path.isfile(csv_path)

with open(csv_path, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["filename", "label"])

    for face_shape in os.listdir(test_dir):
        face_folder = os.path.join(test_dir, face_shape)
        if not os.path.isdir(face_folder):
            continue

        for filename in os.listdir(face_folder):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                filepath = os.path.join(face_folder, filename)
                writer.writerow([filepath, face_shape])
                print(f"Added {filepath} → {face_shape}")

print("✅ CSV creation completed.")