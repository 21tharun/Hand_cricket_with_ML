from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set constants
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

# Create an ImageDataGenerator
train_datagen = ImageDataGenerator(
    rescale=1./255,              # Normalize pixel values
    validation_split=0.2,        # 80% train, 20% validation
    rotation_range=15,          # Augmentations
    zoom_range=0.1,
    shear_range=0.1,
    horizontal_flip=True
)

# Load training data
train_data = train_datagen.flow_from_directory(
    'dataset',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

# Load validation data
val_data = train_datagen.flow_from_directory(
    'dataset',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)
