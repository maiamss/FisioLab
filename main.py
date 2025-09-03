import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_no, handLms in enumerate(result.multi_hand_landmarks):
            print(f"--- Mão {hand_no+1} ---")
            for id, lm in enumerate(handLms.landmark):
                print(f"Landmark {id}: x={lm.x:.3f}, y={lm.y:.3f}, z={lm.z:.3f}")

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hands", frame)
    if cv2.waitKey(1) & 0xFF == 27:

cap.release()
cv2.destroyAllWindows()
