import cv2
import mediapipe as mp
import numpy as np
import pickle

# 1. Load the trained AI model
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

GESTURES = ["Thumbs_Up", "Peace_Sign", "Open_Palm"]

# 2. Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("Deploying Upgraded Live Tracking... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    prediction_text = "No Hand Detected"
    color = (255, 0, 0)  # Default Blue

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            
            # UPGRADE: Get probabilities instead of a blind guess
            probabilities = model.predict_proba([landmarks])[0]
            max_prob = np.max(probabilities)
            predicted_class = np.argmax(probabilities)

            # Only display the gesture if the network is more than 80% confident
            if max_prob > 0.80:
                prediction_text = f"{GESTURES[predicted_class]} ({max_prob*100:.1f}%)"
                color = (0, 255, 0)  # Safe Green for confirmed gestures
            else:
                prediction_text = "Analyzing / Uncertain..."
                color = (0, 165, 255)  # Warning Orange
            
            # Draw skeleton overlay
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # UI Box Overlay
    cv2.putText(frame, f"Gesture: {prediction_text}", (40, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    cv2.imshow("Upgraded AI Tracking Engine", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()