import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from utils import batch_generator 

# --- CONFIGURATION ---
DATA_PATH = '.'
IMG_FOLDER = 'IMG'
CSV_FILE = 'driving_log_jungle.csv' 
MODEL_TO_LOAD = 'VGG16_model.h5'
NEW_MODEL_NAME = 'VGG16_Jungle_model.h5'
# ---------------------

def smart_load_data(path, csv_file):
    print("--- DIAGNOSTIC DATA LOADING ---")
    
    # 1. Check if IMG folder exists
    img_dir = os.path.join(path, IMG_FOLDER)
    if not os.path.exists(img_dir):
        print(f"CRITICAL ERROR: The folder '{img_dir}' does not exist.")
        return []

    # 2. Scan the IMG folder
    actual_files = set(os.listdir(img_dir))
    print(f"Found {len(actual_files)} files in your '{IMG_FOLDER}' folder.")
    
    # 3. Load CSV
    csv_path = os.path.join(path, csv_file)
    if not os.path.exists(csv_path):
        print(f"CRITICAL ERROR: CSV file '{csv_file}' not found.")
        return []
    
    # Load CSV (header=None ensures we don't accidentally skip the first row if it's data)
    # But we will handle the text header manually below.
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']
    data = pd.read_csv(csv_path, names=columns)
    print(f"Loaded CSV with {len(data)} rows.")

    # 4. "Smart Match" Logic
    valid_data = []
    print("Attempting to match CSV entries to actual files...")
    
    new_rows = []
    matched_count = 0
    
    for index, row in data.iterrows():
        # Get filename
        c_path = str(row['center'])
        c_name = c_path.split('/')[-1].split('\\')[-1].strip()
        
        l_path = str(row['left'])
        l_name = l_path.split('/')[-1].split('\\')[-1].strip()
        
        r_path = str(row['right'])
        r_name = r_path.split('/')[-1].split('\\')[-1].strip()
        
        # Check if file exists
        if c_name in actual_files:
            # Update path to be absolute
            row['center'] = os.path.join(img_dir, c_name)
            row['left']   = os.path.join(img_dir, l_name)
            row['right']  = os.path.join(img_dir, r_name)
            new_rows.append(row)
            matched_count += 1
        else:
            if index == 0:
                print(f"MISMATCH EXAMPLE: CSV asks for '{c_name}', but it is NOT in the IMG folder.")

    if matched_count == 0:
        print("\n!!! FATAL ERROR: 0 matches found !!!")
        return pd.DataFrame()
        
    print(f"Successfully matched {matched_count} images for training.")
    return pd.DataFrame(new_rows)

def main():
    # 1. Load Data
    data = smart_load_data(DATA_PATH, CSV_FILE)
    
    if len(data) == 0:
        return 

    # --- FIX START: Convert 'steering' to Numbers ---
    print("Converting steering data to numbers...")
    try:
        data['steering'] = pd.to_numeric(data['steering'])
    except ValueError:
        print("Error: Non-numeric data found in steering column. Attempting to clean...")
        # Force conversion, turn errors into NaN, then drop them
        data['steering'] = pd.to_numeric(data['steering'], errors='coerce')
        data = data.dropna(subset=['steering'])
    # --- FIX END ---

    # 2. Prepare Data
    center_paths = data['center'].values
    left_paths = data['left'].values
    right_paths = data['right'].values

    steering_center = data['steering'].values
    correction = 0.4 
    steering_left = steering_center + correction
    steering_right = steering_center - correction

    X = np.concatenate([center_paths, left_paths, right_paths])
    y = np.concatenate([steering_center, steering_left, steering_right])
    
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Load Model
    print(f"Loading base model: {MODEL_TO_LOAD}...")
    try:
        model = load_model(MODEL_TO_LOAD, safe_mode=False, compile=False)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.compile(loss='mse', optimizer=Adam(learning_rate=1e-5))

    # 4. Train
    print("Starting fine-tuning...")
    checkpoint = ModelCheckpoint(NEW_MODEL_NAME, monitor='val_loss', save_best_only=True, verbose=1)
    
    steps_train = len(X_train) // 32
    steps_valid = len(X_valid) // 32
    if steps_train == 0: steps_train = 1
    if steps_valid == 0: steps_valid = 1

    model.fit(
        batch_generator(X_train, y_train, 32, True),
        steps_per_epoch=steps_train, 
        epochs=5,
        validation_data=batch_generator(X_valid, y_valid, 32, False),
        validation_steps=steps_valid,
        callbacks=[checkpoint],
        verbose=1
    )
    print(f"\nSUCCESS! Model saved to {NEW_MODEL_NAME}")

if __name__ == '__main__':
    main()