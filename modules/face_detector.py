import cv2
import mediapipe as mp

# Initialize Face Detection for "Humanity" check
mp_face_detection = mp.solutions.face_detection.FaceDetection(
    model_selection=1,  # 1 is better for faces further than 2 meters, 0 for close-up
    min_detection_confidence=0.5  # Higher threshold to filter out pets/objects
)

# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5  # Increased confidence
)


def get_landmarks(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 1. First, check if a HUMAN face is detected with high confidence
    detection_results = mp_face_detection.process(rgb)

    if not detection_results.detections:
        print("Error: No human face detected.")
        return None

    # Optional: Check the score of the first detection
    score = detection_results.detections[0].score[0]
    if score < 0.65:  # Strict threshold
        print(f"Error: Low confidence human detection ({score:.2f}).")
        return None

    # 2. If it passes as human, get the landmarks
    results = mp_face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        print("Error: Could not map face features.")
        return None

    h, w, _ = image.shape
    # Convert normalized landmarks to pixel coordinates
    landmarks = [(int(lm.x * w), int(lm.y * h))
                 for lm in results.multi_face_landmarks[0].landmark]

    return landmarks