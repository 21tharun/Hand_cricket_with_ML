import cv2
import os

gesture_id = input("Enter gesture label (1–6): ")
save_path = f'dataset/{gesture_id}'
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("[INFO] Press 's' to save an image, 'q' to quit.")

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    # Show the current count
    cv2.putText(frame, f'Gesture: {gesture_id} | Count: {count}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show a rectangle where the hand should be placed
    cv2.rectangle(frame, (100, 100), (400, 400), (255, 0, 0), 2)

    cv2.imshow("Capture Hand Gesture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        # Crop only the hand region (optional)
        crop = frame[100:400, 100:400]
        cv2.imwrite(f"{save_path}/{count}.jpg", crop)
        print(f"[SAVED] {save_path}/{count}.jpg")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
