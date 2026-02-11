import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import os


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
model = tf.keras.models.load_model("custom_model.h5")


hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0
final_text = ""

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            h, w, c = frame.shape
            lm = hand_landmarks.landmark

            # Get index finger tip
            x = int(lm[8].x * w)
            y = int(lm[8].y * h)

            # Check if index finger is up
            if lm[8].y < lm[6].y:
                # DRAW MODE
                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 255, 255), 5)
                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = 0, 0

            # ERASE MODE → if index + middle finger up
            if lm[8].y < lm[6].y and lm[12].y < lm[10].y:
                cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
                cv2.circle(canvas, (x, y), 30, (0, 0, 0), -1)

    combined = cv2.add(frame, canvas)

    h, w, _ = combined.shape

    # -------- Title --------
    cv2.putText(combined,
                "Welcome to Air Number Recognizer",
                (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 0), 2)

    # -------- Presented By --------
    cv2.putText(combined,
                "Presented by HashLyfe",
                (40, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255), 2)

    # -------- Predicted Numbers --------
    cv2.putText(combined,
                "Predicted:",
                (40, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 200, 0), 2)

    cv2.putText(combined,
                final_text,
                (40, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0), 3)

    # -------- Instructions --------
    controls_text = "C = Clear      S = Predict      0-9 = Save      Q = Exit"

    # Get text size to center it
    (text_width, text_height), _ = cv2.getTextSize(
        controls_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        2
    )

    # Center horizontally
    x_position = (w - text_width) // 2
    y_position = h - 20

    cv2.putText(combined,
                controls_text,
                (x_position, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                2)

    cv2.imshow("Air Writing - HashLyfe Edition", combined)

    key = cv2.waitKey(1) & 0xFF

    # ---------------- PREDICTION MODE ----------------
    if key == ord('s'):

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        coords = cv2.findNonZero(gray)

        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped = gray[y:y + h, x:x + w]

            padding = 20
            cropped = cv2.copyMakeBorder(
                cropped,
                padding, padding, padding, padding,
                cv2.BORDER_CONSTANT,
                value=0
            )

            resized = cv2.resize(cropped, (28, 28))
            resized = cv2.bitwise_not(resized)

            resized = resized.astype("float32") / 255.0
            resized = resized.reshape(1, 28, 28, 1)

            prediction = model.predict(resized)
            predicted_digit = np.argmax(prediction)

            final_text += str(predicted_digit)

            print("Predicted:", predicted_digit)

            canvas = np.zeros_like(frame)

    # ---------------- DATASET SAVE MODE ----------------
    if ord('0') <= key <= ord('9'):

        label = chr(key)

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        coords = cv2.findNonZero(gray)

        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped = gray[y:y + h, x:x + w]

            padding = 20
            cropped = cv2.copyMakeBorder(
                cropped,
                padding, padding, padding, padding,
                cv2.BORDER_CONSTANT,
                value=0
            )

            resized = cv2.resize(cropped, (28, 28))
            resized = cv2.bitwise_not(resized)

            save_path = f"dataset/{label}"
            count = len(os.listdir(save_path))

            cv2.imwrite(f"{save_path}/{count}.png", resized)

            print(f"Saved digit {label}")

            canvas = np.zeros_like(frame)

    # Clear
    if key == ord('c'):
        canvas = np.zeros_like(frame)

    # Quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
