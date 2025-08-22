from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from load_dataset import train_data, val_data  # From previous step

# Step 1: Build the CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # Helps prevent overfitting
    Dense(6, activation='softmax')  # 6 output classes
])

# Step 2: Compile the Model
model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Step 3: Train the Model
history = model.fit(
    train_data,
    epochs=10,  # You can increase later
    validation_data=val_data
)

# Step 4: Save the Model
model.save("gesture_model.h5")
print("✅ Model saved as gesture_model.h5")
