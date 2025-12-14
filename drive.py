import socketio
import eventlet
import numpy as np
from flask import Flask
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import cv2

# Initialize socket and flask
sio = socketio.Server()
app = Flask(__name__)
model = None

# Must match the preprocessing in utils.py exactly
def img_preprocess(img):
    img = img[60:135,:,:] # Crop
    img = cv2.resize(img, (200, 66)) # Resize
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV) # YUV
    img = img/255.0 # Normalize
    return img

@sio.on('telemetry')
def telemetry(sid, data):
    if data:
        # 1. Get current speed and image from simulator
        speed = float(data["speed"])
        
        # The simulator sends the image as a base64 string
        image = Image.open(BytesIO(base64.b64decode(data["image"])))
        image = np.asarray(image)
        
        # 2. Preprocess and Predict
        image = img_preprocess(image)
        image = np.array([image])
        
        # Predict steering angle
        # verbose=0 prevents cluttering the terminal
        steering_angle = float(model.predict(image, verbose=0))
        
        # 3. Control throttle based on speed
        # If speed > 10, let off throttle. Else, push gas.
        throttle = 1.0 - speed/9.0
        
        print(f'Steering: {steering_angle:.4f} Throttle: {throttle:.4f} Speed: {speed:.2f}')
        
        # 4. Send control back to simulator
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
    # LOAD YOUR BEST MODEL HERE - change the model name before running the code
    model_filename = 'NVIDIA_Final.h5' 
    
    try:
        # FIX: compile=False skips loading metrics/optimizers (fixes 'mse' error)
        # FIX: safe_mode=False allows Lambda layers
        model = load_model(model_filename, safe_mode=False, compile=False)
        print(f"Model {model_filename} loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        exit()

    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)