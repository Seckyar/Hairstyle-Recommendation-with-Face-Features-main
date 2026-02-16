import cv2
import csv
from modules.face_detector import get_landmarks
from modules.face_shape import classify_face_shape

test_csv = "test_images_men.csv"  # CSV with columns: filename,label
correct = 0
total = 0

with open(test_csv, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        filename, true_label = row
        image = cv2.imread(filename)
        if image is None:
            print(f"Could not read {filename}")
            continue
        landmarks = get_landmarks(image)
        if not landmarks:
            print(f"No face detected in {filename}")
            continue
        pred = classify_face_shape(landmarks)
        print(f"{filename}: predicted={pred}, true={true_label}")
        
        if pred.lower() == true_label.lower():
            correct += 1
        
        total += 1

print(f"Accuracy: {correct}/{total} = {correct/total:.2%}" if total else "No valid test cases.")

