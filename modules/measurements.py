import math
import numpy as np
import cv2

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def estimate_hairline(landmarks):
    # Estimate upper hairline using forehead landmarks
    left_forehead = landmarks[103]   # upper left forehead
    right_forehead = landmarks[332]  # upper right forehead

    mid_x = (left_forehead[0] + right_forehead[0]) // 2
    mid_y = (left_forehead[1] + right_forehead[1]) // 2

    # eyebrow center
    left_brow = landmarks[70]
    right_brow = landmarks[300]
    brow_mid_y = (left_brow[1] + right_brow[1]) // 2

    forehead_height = brow_mid_y - mid_y

    hairline_y = mid_y - forehead_height  # extend upward
    return (mid_x, hairline_y)

def chin_sharpness(jaw_points):
    """
    Measures how pointed the chin is.
    jaw_points: list of points along jawline from left jaw to right jaw
    Returns: ratio of vertical protrusion of chin tip to jaw width
    """
    jaw_points = np.array(jaw_points)
    chin = jaw_points[len(jaw_points)//2]
    left = jaw_points[0]
    right = jaw_points[-1]

    jaw_width = dist(left, right)

    # Line equation from left to right jaw
    A = right[1] - left[1]
    B = left[0] - right[0]
    C = right[0]*left[1] - left[0]*right[1]

    # Distance from chin tip to jaw line
    dist_to_line = abs(A*chin[0] + B*chin[1] + C) / math.sqrt(A**2 + B**2)
    sharpness = dist_to_line / jaw_width
    return sharpness, chin, jaw_points

def get_face_measurements(landmarks):
    # Widths
    forehead_w = dist(landmarks[54], landmarks[284])
    cheek_w = dist(landmarks[116], landmarks[345])
    jaw_w = dist(landmarks[172], landmarks[397])

    hairline = estimate_hairline(landmarks)
    chin_point = landmarks[152]
    face_h = dist(hairline, chin_point)

    # Jaw contour points for chin sharpness
    jaw_contour = [landmarks[i] for i in [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]]
    chin_sharp, chin_tip, jaw_line_points = chin_sharpness(jaw_contour)

    # Ratios
    r_top = forehead_w / cheek_w
    r_bot = jaw_w / cheek_w
    f_ar = face_h / cheek_w

    # print(f"\n--- FACE MEASUREMENTS ---")
    # print(f"Forehead width: {forehead_w:.2f}")
    # print(f"Cheekbone width: {cheek_w:.2f}")
    # print(f"Jaw width: {jaw_w:.2f}")
    # print(f"Face height: {face_h:.2f}")
    # print(f"Chin sharpness: {chin_sharp:.2f}")
    # print(f"RTop (forehead/cheek): {r_top:.2f}")
    # print(f"RBot (jaw/cheek): {r_bot:.2f}")
    # print(f"Face aspect ratio: {f_ar:.2f}")

    return r_top, r_bot, f_ar, chin_sharp, hairline, chin_tip, jaw_line_points