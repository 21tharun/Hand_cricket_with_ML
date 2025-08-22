import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("gesture_model.h5")
labels = ['1', '2', '3', '4', '5', '6']

# Start webcam
cap = cv2.VideoCapture(0)

# Set consistent frame size
frame_width, frame_height = 640, 480
cap.set(3, frame_width)
cap.set(4, frame_height)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)  # Mirror image

    # Define the region of interest (ROI)
    x1, y1, x2, y2 = 200, 100, 450, 350
    roi = frame[y1:y2, x1:x2]
    roi_resized = cv2.resize(roi, (128, 128))  # Match training size
    roi_array = np.array(roi_resized) / 255.0  # Normalize
    roi_array = roi_array.reshape(1, 128, 128, 3)  # Model expects batch

    # Predict
    prediction = model.predict(roi_array)
    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index]

    # Draw box and result
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.putText(frame, f"Prediction: {labels[class_index]} ({confidence:.2f})", 
                (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Live Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
