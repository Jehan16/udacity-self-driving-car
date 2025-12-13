import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Convolution2D, Flatten, Dense, Dropout, Lambda, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from utils import batch_generator 

# --- CONFIGURATION ---
DATA_PATH = '.'
IMG_FOLDER = 'IMG'
CSV_FILE = 'driving_log.csv' 
MODEL_NAME = 'NVIDIA_Final.h5'
# ---------------------

def smart_load_data(path, csv_file):
    print("--- SCANNING DATASET ---")
    img_dir = os.path.join(path, IMG_FOLDER)
    if not os.path.exists(img_dir):
        print(f"ERROR: '{img_dir}' folder not found.")
        return []

    actual_files = set(os.listdir(img_dir))
    print(f"Found {len(actual_files)} physical images.")
    
    csv_path = os.path.join(path, csv_file)
    # Attempt to read with header=None first
    data = pd.read_csv(csv_path, header=None) 
    data.columns = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']
    
    print(f"CSV contains {len(data)} records. Matching paths...")
    
    new_rows = []
    matched_count = 0
    
    for index, row in data.iterrows():
        c_name = str(row['center']).split('/')[-1].split('\\')[-1].strip()
        l_name = str(row['left']).split('/')[-1].split('\\')[-1].strip()
        r_name = str(row['right']).split('/')[-1].split('\\')[-1].strip()
        
        if c_name in actual_files:
            row['center'] = os.path.join(img_dir, c_name)
            row['left']   = os.path.join(img_dir, l_name)
            row['right']  = os.path.join(img_dir, r_name)
            new_rows.append(row)
            matched_count += 1
            
    print(f"Successfully matched {matched_count} records.")
    return pd.DataFrame(new_rows)

def model_nvidia():
    model = Sequential()
    
    # --- FIX IS HERE ---
    # We removed the Lambda normalization layer because utils.py already normalizes images.
    # We use Input(shape) as recommended by the warning logs.
    model.add(Input(shape=(66, 200, 3)))
    
    # Standard NVIDIA layers
    model.add(Convolution2D(24, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(36, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(48, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(64, (3, 3), activation='elu'))
    model.add(Convolution2D(64, (3, 3), activation='elu'))
    model.add(Flatten())
    model.add(Dropout(0.5)) 
    model.add(Dense(100, activation='elu'))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))
    return model

def main():
    # 1. Load Data
    data = smart_load_data(DATA_PATH, CSV_FILE)
    if len(data) == 0: return

    # Clean steering data
    print("Cleaning steering values...")
    data['steering'] = pd.to_numeric(data['steering'], errors='coerce')
    data = data.dropna(subset=['steering'])

    # 2. Extract Paths & Angles
    center_paths = data['center'].values
    left_paths = data['left'].values
    right_paths = data['right'].values
    angles = data['steering'].values

    # 3. Combine & Balance
    print("Balancing dataset (Removing straight roads)...")
    X_final = []
    y_final = []
    
    correction = 0.25 
    
    straight_count = 0
    kept_straight = 0
    
    for i in range(len(angles)):
        # If it's a curve, KEEP IT
        if abs(angles[i]) > 0.05:
            X_final.append(center_paths[i]); y_final.append(angles[i])
            X_final.append(left_paths[i]);   y_final.append(angles[i] + correction)
            X_final.append(right_paths[i]);  y_final.append(angles[i] - correction)
        
        # If it's straight
        else:
            straight_count += 1
            # Only keep 20% of straight roads
            if np.random.rand() < 0.2:
                X_final.append(center_paths[i]); y_final.append(angles[i])
                X_final.append(left_paths[i]);   y_final.append(angles[i] + correction)
                X_final.append(right_paths[i]);  y_final.append(angles[i] - correction)
                kept_straight += 1

    X = np.array(X_final)
    y = np.array(y_final)
    
    print(f"Original Straights: {straight_count} -> Kept: {kept_straight}")
    print(f"Final training set size: {len(X)} images")

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Train
    print(f"Training NVIDIA model...")
    model = model_nvidia()
    model.compile(loss='mse', optimizer=Adam(learning_rate=1e-4))

    checkpoint = ModelCheckpoint(MODEL_NAME, monitor='val_loss', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    # Calculate steps explicitly to prevent warnings
    steps_train = len(X_train) // 32
    steps_valid = len(X_valid) // 32

    model.fit(
        batch_generator(X_train, y_train, 32, True),
        steps_per_epoch=steps_train, 
        epochs=10,
        validation_data=batch_generator(X_valid, y_valid, 32, False),
        validation_steps=steps_valid,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    print(f"Done. Model saved as {MODEL_NAME}")

if __name__ == '__main__':
    main()