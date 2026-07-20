import cv2
import mediapipe as mp
import numpy as np
import os

# Define the gestures you want to collect data for
GESTURES = ["Thumbs_Up", "Peace_Sign", "Open_Palm"]
SAMPLES_PER_GESTURE = 100  # Number of frames to record per gesture

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
dataset = []
labels = []

print("Starting data collection pipeline...")

for gesture_idx, gesture_name in enumerate(GESTURES):
    print(f"\nPrepare to show gesture: '{gesture_name.upper()}'")
    print("Press 's' to START recording this gesture when ready...")
    
    # Wait for the user to press 's'
    while True:
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Press 's' to start: {gesture_name}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Data Collector", frame)
        if cv2.waitKey(1) & 0xFF == ord('s'):
            break

    # Start collecting samples
    count = 0
    while count < SAMPLES_PER_GESTURE:
        success, frame = cap.read()
        if not success:
            continue
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract 21 points (x, y, z) -> 63 total values
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                
                # Append to our tracking arrays
                dataset.append(landmarks)
                labels.append(gesture_idx)
                
                # Draw skeleton on screen so you know it's tracking
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
                count += 1

        cv2.putText(frame, f"Recording: {count}/{SAMPLES_PER_GESTURE}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Data Collector", frame)
        cv2.waitKey(1)

# Save the dataset to your Desktop folder
np.save("X_data.npy", np.array(dataset))
np.save("y_data.npy", np.array(labels))

cap.release()
cv2.destroyAllWindows()
print("\nSuccess! Dataset files 'X_data.npy' and 'y_data.npy' saved to your folder.")