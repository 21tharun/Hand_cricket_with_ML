import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Step 1: Load the trained model
model = load_model('gesture_model.h5')

# Step 2: Prepare your validation dataset
# This assumes you're using a DirectoryIterator or tf.data.Dataset
# Example using ImageDataGenerator:
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255)

val_data = datagen.flow_from_directory(
    'dataset',  # Replace with your actual path
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False  # Important for matching labels and predictions
)

# Step 3: Make predictions
y_pred_probs = model.predict(val_data)
y_pred = np.argmax(y_pred_probs, axis=1)

# Step 4: Get true labels
y_true = val_data.classes  # Works because shuffle=False

# Step 5: Generate and display confusion matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=val_data.class_indices.keys())
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()
