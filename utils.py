import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
import matplotlib.image as mpimg
from imgaug import augmenters as iaa
import cv2
import random

def load_data(path, csv_file):
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']
    csv_path = os.path.join(path, csv_file)
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")
        
    data = pd.read_csv(csv_path, names=columns)
    
    def get_local_path(filename):
        clean_filename = filename.split('/')[-1].strip()
        return os.path.join(path, 'IMG', clean_filename)

    data['center'] = data['center'].apply(get_local_path)
    data['left'] = data['left'].apply(get_local_path)
    data['right'] = data['right'].apply(get_local_path)
    
    # Check for missing files
    data['exists'] = data['center'].apply(os.path.exists)
    valid_data = data[data['exists']].copy()
    
    return valid_data

def random_shadow(img):
    # Add random shadows to force model to look for lines, not just road color
    h, w = img.shape[0], img.shape[1]
    co1 = [np.random.randint(0, w), 0]
    co2 = [np.random.randint(0, w), h]
    c1, c2 = np.random.randint(0, w), np.random.randint(0, w)
    
    mask = np.zeros_like(img)
    # Define the shadow polygon
    poly = np.array([[co1[0], co1[1]], [co2[0], co2[1]], [c1, h], [c2, 0]], dtype=np.int32)
    cv2.fillPoly(mask, [poly], (0, 0, 0)) # Fill with 0 (black)
    
    # Overlay shadow
    mask = mask.astype(bool)
    img_hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    # Darken the pixels in the shadow zone
    img_hls[:, :, 1][mask[:, :, 0]] = img_hls[:, :, 1][mask[:, :, 0]] * 0.5
    return cv2.cvtColor(img_hls, cv2.COLOR_HLS2RGB)

def augment_image(img_path, steering_angle):
    if not os.path.exists(img_path):
        return np.zeros((66, 200, 3)).astype(np.uint8), steering_angle

    img = mpimg.imread(img_path)
    
    # 1. Random Pan (Translation)
    trans_x = 100 * (np.random.rand() - 0.5)
    trans_y = 10 * (np.random.rand() - 0.5)
    steering_angle += trans_x * 0.002
    trans_m = np.float32([[1, 0, trans_x], [0, 1, trans_y]])
    height, width = img.shape[:2]
    img = cv2.warpAffine(img, trans_m, (width, height))

    # 2. Random Shadow (NEW! Crucial for the dirt path)
    if np.random.rand() < 0.5:
        img = random_shadow(img)
        
    # 3. Random Brightness
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    brightness = 0.2 + np.random.uniform()
    hsv[:,:,2] = hsv[:,:,2] * brightness
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 4. Random Flip
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
        steering_angle = -steering_angle
    
    return img, steering_angle

def preprocess_image(img):
    if img is None: return np.zeros((66, 200, 3))
    img = img[50:140, :, :] # Crop less to see hills better
    img = cv2.resize(img, (200, 66))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = img / 255.0
    return img

def batch_generator(image_paths, steering_angles, batch_size, is_training):
    while True:
        batch_img = []
        batch_steering = []
        for i in range(batch_size):
            idx = random.randint(0, len(image_paths) - 1)
            img_path = image_paths[idx]
            steering = steering_angles[idx]
            try:
                if is_training:
                    img, steering = augment_image(img_path, steering)
                else:
                    img = mpimg.imread(img_path)
                img = preprocess_image(img)
                batch_img.append(img)
                batch_steering.append(steering)
            except: continue
        yield (np.asarray(batch_img), np.asarray(batch_steering))