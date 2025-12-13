import socketio
import eventlet
import numpy as np
from flask import Flask
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import cv2

sio = socketio.Server()
app = Flask(__name__)
model = None

# Global variables for "Stuck Detection"
stuck_counter = 0
is_reversing = False

def img_preprocess(img):
    # CRITICAL: Must match the crop used in training!
    # If you used the new utils.py, ensure this matches.
    # Standard NVIDIA crop:
    img = img[60:135,:,:] 
    img = cv2.resize(img, (200, 66)) 
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV) 
    img = img/255.0 
    return img

@sio.on('telemetry')
def telemetry(sid, data):
    global stuck_counter, is_reversing
    
    if data:
        speed = float(data["speed"])
        image = Image.open(BytesIO(base64.b64decode(data["image"])))
        image = np.asarray(image)
        image = img_preprocess(image)
        image = np.array([image])
        
        # 1. PREDICT
        # We multiply by 1.5 to fix UNDER-STEERING on sharp Jungle turns
        steering_angle = float(model.predict(image, verbose=0)) * 1.5
        
        # 2. STUCK DETECTION (Reverse Logic)
        # If speed is near 0 but we are pushing the gas, we are stuck.
        if abs(speed) < 1.0:
            stuck_counter += 1
        else:
            stuck_counter = 0 # Reset if moving
            is_reversing = False

        # If stuck for ~50 frames, start reversing
        if stuck_counter > 50:
            is_reversing = True
        
        # 3. THROTTLE LOGIC
        if is_reversing:
            # Back up straight
            throttle = -0.5
            steering_angle = 0 
            # If we back up fast enough, stop reversing and drive forward
            if stuck_counter > 150: 
                stuck_counter = 0
                is_reversing = False
            else:
                stuck_counter += 1 # Keep counting to time the reverse duration
                
        else:
            # NORMAL DRIVING
            # Dynamic Speed: If steering hard, go SLOW. If straight, go faster.
            if abs(steering_angle) > 0.1:
                target_speed = 9.0  # Slow for corners
            else:
                target_speed = 12.0 # Faster for straights
            
            throttle = 1.0 - speed/target_speed

        print(f'Steer: {steering_angle:.3f} | Throttle: {throttle:.2f} | Speed: {speed:.2f} | Stuck: {stuck_counter}')
        
        send_control(steering_angle, throttle)
    else:
        sio.emit('manual', data={}, skip_sid=True)

@sio.on('connect')
def connect(sid, environ):
    print("Connected to Simulator")
    send_control(0, 0)

def send_control(steering_angle, throttle):
    sio.emit("steer", data={
        'steering_angle': steering_angle.__str__(),
        'throttle': throttle.__str__()
    }, skip_sid=True)

if __name__ == '__main__':
    # Load your best NVIDIA model
    model_filename = 'NVIDIA_Final.h5' 
    
    try:
        model = load_model(model_filename, safe_mode=False, compile=False)
        print(f"Model {model_filename} loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        exit()

    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)