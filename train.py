import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import pandas as pd

# Import our custom modules
from utils import load_data, batch_generator
from models import model_lenet, model_nvidia, model_custom_deep, model_vgg16, model_resnet

# ---------------- CONFIGURATION ----------------
DATA_PATH = '.' 
CSV_FILE = 'driving_log.csv'
# -----------------------------------------------

def main():
    # 1. Load Data
    print("Loading data...")
    try:
        data = load_data(DATA_PATH, CSV_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find file at {os.path.join(DATA_PATH, CSV_FILE)}")
        return

    # --- STEP 1: COMBINE CAMERAS ---
    print("Preparing data with multi-camera correction...")
    
    center_paths = data['center'].values
    left_paths = data['left'].values
    right_paths = data['right'].values

    steering_center = data['steering'].values
    correction = 0.4  # Increased slightly to help with sharp turns
    steering_left = steering_center + correction
    steering_right = steering_center - correction

    # Concatenate all data
    X = np.concatenate([center_paths, left_paths, right_paths])
    y = np.concatenate([steering_center, steering_left, steering_right])
    
    print(f"Total raw samples: {len(X)}")

    # --- STEP 2: DATA BALANCING (CRITICAL FIX) ---
    # Remove 70% of samples where the car is driving straight.
    # This forces the model to learn how to turn.
    print("Balancing data (removing excessive straight driving samples)...")
    
    X_balanced = []
    y_balanced = []
    
    for i in range(len(y)):
        # If steering angle is close to 0 (straight)
        if abs(y[i]) < 0.1:
            # Only keep 30% of these samples (randomly)
            if np.random.rand() < 0.3:
                X_balanced.append(X[i])
                y_balanced.append(y[i])
        else:
            # Keep ALL curve samples
            X_balanced.append(X[i])
            y_balanced.append(y[i])
            
    X = np.array(X_balanced)
    y = np.array(y_balanced)
    
    print(f"Balanced Dataset Size: {len(X)} (Models will now focus on turns)")

    # Split into Train and Validation
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

    # Dictionary of models
    models = {
        "LeNet": model_lenet(),
        "NVIDIA": model_nvidia(),
        "CustomDeep": model_custom_deep(),
        "VGG16": model_vgg16(),
        "ResNet50": model_resnet()
    }

    history_dict = {}

    # 3. Training Loop
    for name, model in models.items():
        print(f"\nTraining Model: {name}")
        model.compile(loss='mse', optimizer=Adam(learning_rate=1e-4))
        
        checkpoint = ModelCheckpoint(f'{name}_model.h5', monitor='val_loss', save_best_only=True, verbose=1)
        
        history = model.fit(
            batch_generator(X_train, y_train, 32, True),
            steps_per_epoch=300, 
            epochs=10, 
            validation_data=batch_generator(X_valid, y_valid, 32, False),
            validation_steps=200,
            callbacks=[checkpoint],
            verbose=1
        )
        history_dict[name] = history.history

    # 4. Plot Results
    print("\nPlotting results...")
    plt.figure(figsize=(15, 10))
    for name, history in history_dict.items():
        plt.plot(history['loss'], label=f'{name} Train Loss')
        plt.plot(history['val_loss'], linestyle='--', label=f'{name} Val Loss')

    plt.title('CNN Models Comparison - MSE Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Mean Squared Error (MSE)')
    plt.legend()
    plt.grid(True)
    plt.savefig('model_comparison.png')
    plt.show()
    print("Training complete.")

if __name__ == "__main__":
    main()