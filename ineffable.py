import os
import subprocess
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

REQUIRED_PACKAGES = ['tensorflow', 'Pillow', 'numpy']
TRAINING_DIR = 'training_data'
MODEL_DIR = 'model'
IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 16
EPOCHS = 50
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, 'breed_classifier_model.h5')
CLASSES_SAVE_PATH = os.path.join(MODEL_DIR, 'class_names.json')

def install_package(package):
    print(f"Installing {package}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"Successfully installed {package}.")
    except subprocess.CalledProcessError as e:
        print(f"Error installing {package}: {e}")
        print("Please try installing it manually: pip install " + package)
        sys.exit(1)

def check_dependencies():
    print("--- Checking for required libraries ---")
    for package in REQUIRED_PACKAGES:
        try:
            __import__(package)
            print(f"{package} is already installed.")
        except ImportError:
            print(f"{package} not found.")
            install_package(package)
    print("--- All dependencies are satisfied ---\n")

def create_training_structure():
    print(f"--- Checking for '{TRAINING_DIR}' directory ---")
    if not os.path.exists(TRAINING_DIR):
        print(f"'{TRAINING_DIR}' directory not found. Creating it for you.")
        os.makedirs(TRAINING_DIR)
        os.makedirs(os.path.join(TRAINING_DIR, 'Gir_Cattle'))
        os.makedirs(os.path.join(TRAINING_DIR, 'Murrah_Buffalo'))
        print(f"\nPlease add your training images to the respective subdirectories inside '{TRAINING_DIR}'.")
        print("For example: 'training_data/Gir_Cattle/image1.jpg'")
        return False
    subdirs = [d for d in os.listdir(TRAINING_DIR) if os.path.isdir(os.path.join(TRAINING_DIR, d))]
    if not subdirs:
        print(f"Error: The '{TRAINING_DIR}' directory is empty.")
        print("Please create subdirectories for each breed and add at least 10 images to each.")
        return False
    print(f"Found {len(subdirs)} breed categories in '{TRAINING_DIR}'.")
    return True

def build_model(num_classes):
    print("\n--- Building the neural network model ---")
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    print("--- Model Summary ---")
    model.summary()
    return model

def train_model():
    if not create_training_structure():
        sys.exit(1)
    if not os.path.exists(MODEL_DIR):
        print(f"--- Creating model directory at '{MODEL_DIR}' ---")
        os.makedirs(MODEL_DIR)
    print("\n--- Preparing data generators ---")
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )
    train_generator = datagen.flow_from_directory(
        TRAINING_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )
    validation_generator = datagen.flow_from_directory(
        TRAINING_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    num_classes = len(train_generator.class_indices)
    if num_classes == 0:
        print("Error: No image classes found. Make sure you have images in the subdirectories.")
        sys.exit(1)
    print(f"Found {num_classes} classes: {list(train_generator.class_indices.keys())}")
    class_indices = train_generator.class_indices
    class_names = {v: k for k, v in class_indices.items()}
    with open(CLASSES_SAVE_PATH, 'w') as f:
        json.dump(class_names, f)
    print(f"Class names saved to '{CLASSES_SAVE_PATH}'")
    model = build_model(num_classes)
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001)
    steps_per_epoch = train_generator.samples // BATCH_SIZE
    if steps_per_epoch == 0 and train_generator.samples > 0:
        steps_per_epoch = 1
    validation_steps = validation_generator.samples // BATCH_SIZE
    if validation_steps == 0 and validation_generator.samples > 0:
        validation_steps = 1
    validation_data = validation_generator if validation_generator.samples > 0 else None
    if not validation_data:
        print("\nWarning: Not enough validation data. Skipping validation.")
    print("\n--- Starting model training ---")
    print(f"This may take a while depending on your dataset size and PC specs...")
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        validation_data=validation_data,
        validation_steps=validation_steps if validation_data else None,
        epochs=EPOCHS,
        callbacks=[early_stopping, reduce_lr]
    )
    model.save(MODEL_SAVE_PATH)
    print(f"\n--- Training complete! Model saved to '{MODEL_SAVE_PATH}' ---")

if __name__ == '__main__':
    print("============================================")
    print("=    Ineffable Breed Classifier Setup      =")
    print("============================================")
    check_dependencies()
    train_model()
    print("\nSetup and training process finished successfully.")
    print("You can now run the 'classifier_gui.py' to use the application.")
