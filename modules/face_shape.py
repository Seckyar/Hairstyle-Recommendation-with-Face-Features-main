from modules.measurements import get_face_measurements


def classify_face_shape(landmarks):
    r_top, r_bot, f_ar, chin_sharp, hairline, chin_tip, jaw_line = get_face_measurements(landmarks)
    fAR = f_ar
    RTop = r_top
    RBot = r_bot

    print("\n--- CLASSIFICATION LOGIC ---")
    print(f"fAR={fAR:.2f}, RTop={RTop:.2f}, RBot={RBot:.2f}, chin_sharp={chin_sharp:.2f}")

    # Check most restrictive first (smallest ratios / chin sharpness)

    #: very soft chin, balanced widths, small height
    if fAR <= 1.47 and abs(RTop - RBot) < 0.12 and chin_sharp < 0.3:
        print("Round Reason: Short face, soft chin, balanced widths")
        return "Round"
    #: wide jaw, sharp chin
    if fAR < 1.55 and abs(RTop - RBot) < 0.08 and chin_sharp < 0.33:
        print("Square Reason: Wide jaw, sharp chin")
        return "Square"

    #: tall, narrow face
    if fAR > 1.47 and abs(RTop - RBot) < 0.1 and chin_sharp < 0.35:
        print("Oblong Reason: Tall, narrow face")
        return "Oblong"

    # OVAL: balanced proportions
    if fAR < 1.55 and chin_sharp > 0.32:
        print("Oval Reason: Balanced but taller face")
        return "Oval"

    print("Oval Reason: Balanced proportions")
    return "Oval"