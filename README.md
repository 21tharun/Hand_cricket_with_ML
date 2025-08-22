# Hand Cricket with CNN & Live Gesture Recognition  

This project implements a **Hand Cricket game** using a **Convolutional Neural Network (CNN)** trained on custom hand gesture images. The system uses your webcam for gesture-based input (numbers 1–6 using fingers) and lets you play cricket against the computer.  

---

## 📂 Project Structure  

```
Hand-Cricket-CNN/
│
├── capture_gestures.py      # Capture gesture images for dataset
├── load_dataset.py          # Preprocess dataset into train/test sets
├── train_model.py           # Train the CNN model
├── confusion_matrix.py      # Evaluate the model
├── predict_live.py          # Test live gesture predictions
├── HandTrackingModule.py    # Hand detection and landmark utilities
├── HandCricket.py           # Main Hand Cricket game script
│
├── dataset/                 # Stores captured images of gestures
├── models/                  # Stores trained CNN model
├── requirements.txt         # Dependencies list
└── README.md                # Documentation
```

---

## ⚙️ Installation  

### 1. Clone the Repository  
```bash
git clone https://github.com/your-username/Hand-Cricket-CNN.git
cd Hand-Cricket-CNN
```

### 2. Install Requirements  
```bash
pip install -r requirements.txt
```

`requirements.txt` contains:  

```txt
opencv-python
mediapipe
tensorflow
keras
numpy
matplotlib
scikit-learn
```

---

## 🚀 Step-by-Step Execution  

### **Step 1: Capture Gesture Images**  
Run the script to capture training images of your hand gestures (1–6 fingers):  

```bash
python capture_gestures.py
```

- Place your hand inside the camera view.  
- Press the key (for example, `1` for one finger) to capture images for that gesture.  
- Repeat for all gestures (1–6).  
- Images are saved in the `dataset/` folder in separate subfolders.  

👉 **Tip**: Capture at least **100–150 images per gesture** for good accuracy.  

---

### **Step 2: Load and Preprocess Dataset**  
Once images are captured, preprocess the dataset:  

```bash
python load_dataset.py
```

- Splits data into **training** and **testing** sets.  
- Normalizes images for CNN input.  
- Creates `.npy` files (NumPy arrays) for faster loading.  

---

### **Step 3: Train the CNN Model**  
Now train your gesture recognition CNN:  

```bash
python train_model.py
```

- Loads preprocessed dataset.  
- Trains a CNN model.  
- Saves the trained model in the `models/` folder (e.g., `hand_gesture_model.h5`).  

👉 Training may take a few minutes depending on dataset size & hardware.  

---

### **Step 4: Evaluate the Model**  
Check accuracy using a confusion matrix:  

```bash
python confusion_matrix.py
```

- Displays confusion matrix for predictions vs actual gestures.  
- Helps verify which gestures are being misclassified.  

---

### **Step 5: Test Live Gesture Prediction**  
Before playing the game, test if the model predicts gestures correctly:  

```bash
python predict_live.py
```

- Opens the webcam.  
- Shows predicted gesture (1–6) on screen.  
- Useful for debugging hand detection and model accuracy.  

---

### **Step 6: Play the Hand Cricket Game 🎮**  
Finally, launch the game:  

```bash
python HandCricket.py
```

- Webcam opens for real-time gesture input.  
- You (the player) show a number (1–6 fingers).  
- The computer randomly chooses a number.  
- Rules:  
  - If numbers are equal → **Player Out**.  
  - Otherwise → Player’s chosen number is added to score.  
- Game continues until wickets or balls run out.  
- Scoreboard and messages are displayed in the window.  

---

## 📌 Notes  

- Make sure your lighting is good and hand is visible in the camera.  
- The **dataset and model** can be reused, so you don’t need to recapture/retrain every time.  
- If you retrain with more data, accuracy improves.  
- Start with **predict_live.py** to ensure the model recognizes your hand gestures properly before playing the game.  

---

## 🎯 Summary of Execution Order  

1. `capture_gestures.py` → Collect dataset  
2. `load_dataset.py` → Preprocess dataset  
3. `train_model.py` → Train CNN model  
4. `confusion_matrix.py` → Evaluate performance  
5. `predict_live.py` → Test live recognition  
6. `HandCricket.py` → Play the game  
