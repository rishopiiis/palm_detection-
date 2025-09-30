import cv2
import mediapipe as mp
import webbrowser

# === CONFIG ===
YOUTUBE_URL = "https://www.youtube.com/watch?v=URVHRhBSjj8"
PALM_IMG    = r"C:/Users/User/Downloads/python_tracking/palm1.png"
# ==============

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def main():
    cap = cv2.VideoCapture(0)
    palm_ref = cv2.imread(PALM_IMG)

    playing = False
    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                # Draw landmarks and trigger video once
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks,
                                              mp_hands.HAND_CONNECTIONS)
                if not playing:
                    print("Palm detected – opening YouTube video…")
                    webbrowser.open(YOUTUBE_URL)
                    playing = True
            else:
                playing = False  # reset when hand leaves

            if palm_ref is not None:
                h, w = palm_ref.shape[:2]
                frame[0:h, 0:w] = palm_ref

            cv2.imshow("Palm Trigger", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
