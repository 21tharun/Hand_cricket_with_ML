import cv2
import time
import random
import numpy as np
from tensorflow.keras.models import load_model

# Load gesture classification model
model = load_model("gesture_model.h5")
labels = ['1', '2', '3', '4', '5', '6']

cTime = 0
pTime = 0
cap = cv2.VideoCapture(0)

# Increase the OpenCV window size
cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Image", 1000, 700)

res = 0
score = 0
computer_move = 0
comp_score = 0
chance = 0
moves = [1, 2, 3, 4, 5, 6]
bat_bowl = ["Batting", "Bowling"]

def draw_box_text(img, text, pos, font_scale=1, color=(255, 255, 255),
                  bg_color=(0, 0, 0), thickness=2, padding=10, center=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    if center:
        x = x - size[0] // 2
    cv2.rectangle(img, (x - padding, y - size[1] - padding),
                  (x + size[0] + padding, y + padding), bg_color, -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img = cv2.resize(img, (1000, 700))

    # Show current mode
    draw_box_text(img, f'You are {bat_bowl[chance]}!', (10, 90),
                  font_scale=1, color=(0, 255, 0), bg_color=(30, 30, 30))

    # Region of interest for gesture
    x1, y1, x2, y2 = 313, 63, 688, 437
    roi = img[y1:y2, x1:x2]
    roi_resized = cv2.resize(roi, (128, 128))
    roi_normalized = roi_resized / 255.0
    roi_input = roi_normalized.reshape(1, 128, 128, 3)

    # Predict gesture
    prediction = model.predict(roi_input, verbose=0)
    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index]

    # Get result
    res = int(labels[class_index])
    computer_move = random.choice(moves)

    # ✅ PRINT each move
    print(f"Player showed: {res}, Computer chose: {computer_move}")

    # Draw ROI box
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
    draw_box_text(img, f'You: {res} | Computer: {computer_move}', (10, 40),
                  font_scale=1, color=(255, 255, 0), bg_color=(50, 50, 50))

    if chance == 0:
        if res != computer_move:
            score += res
        else:
            chance = 1
            img_black = np.zeros((700, 1000, 3), dtype=np.uint8)
            cx = img_black.shape[1] // 2
            draw_box_text(img_black, "You are OUT!", (cx, 120), font_scale=1.5,
                          color=(0, 0, 255), center=True)
            draw_box_text(img_black, f"Computer Needs {score} to win!", (cx, 180),
                          font_scale=1, color=(0, 255, 255), center=True)
            draw_box_text(img_black, "You are now Bowling!", (cx, 240),
                          font_scale=1, color=(255, 255, 255), center=True)
            draw_box_text(img_black, "Press any button to continue!", (cx, 300),
                          font_scale=1, color=(255, 255, 255), center=True)
            cv2.imshow("Image", img_black)
            cv2.waitKey(0)

    else:
        if res != computer_move:
            comp_score += computer_move
            if comp_score > score:
                break
        else:
            break

    # Scoreboard
    draw_box_text(img, f'Score: You {score} | Computer {comp_score}', (10, 140),
                  font_scale=1, color=(255, 0, 255), bg_color=(0, 0, 50))

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    time.sleep(3)

def black_screen(flag):
    wins = "COMPUTER WINS" if flag == "comp" else "PLAYER WINS"
    img_black = np.zeros((700, 1000, 3), dtype=np.uint8)
    cx = img_black.shape[1] // 2
    draw_box_text(img_black, wins, (cx, 200), font_scale=2,
                  color=(0, 255, 255), center=True)
    draw_box_text(img_black, f"Player Score: {score} | Computer Score: {comp_score}",
                  (cx, 300), font_scale=1.2, color=(255, 255, 255), center=True)
    draw_box_text(img_black, "Press any key to exit!", (cx, 370),
                  font_scale=1, color=(255, 255, 255), center=True)
    cv2.imshow("Image", img_black)
    cv2.waitKey(0)

print(f'{comp_score=}, {score=}')
if comp_score > score:
    black_screen("comp")
else:
    black_screen("player")
