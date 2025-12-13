# Udacity-self-driving-car-simulator

# Self-Driving Car using Convolutional Neural Networks

This project implements a Convolutional Neural Network (CNN) to drive a car autonomously in the Udacity Self-Driving Car Simulator. The model is trained on data collected from the simulator and uses deep learning techniques to predict steering angles based on road images.

## Prerequisites

- **Python 3.10** (Strictly required for compatibility with TensorFlow 2.15 and the Simulator)
- **Udacity Self-Driving Car Simulator**: [Download Here](https://github.com/udacity/self-driving-car-sim)

## Dataset & Pre-trained Models

**[Click Here to Download Dataset & Models (Google Drive)](https://drive.google.com/drive/folders/1XmG-6fZI0Glb_TFGANBxxQTURMoiPgnd?usp=sharing)**

- **Dataset:** Contains the `IMG` folder and `driving_log.csv`.
- **Models:** Contains heavy `.h5` files that were too large for this repository.
- **Instruction:** Download the `IMG` folder and place it in the root directory of this project before training.

---


1. Set Up Virtual Environment (venv)
Open your terminal/command prompt in the project folder and run the commands for your OS.

Create venv specifically with Python 3.10
```bash
py -3.10 -m venv venv
```

2. Activate the environment
```bash
.\venv\Scripts\activate
```

3. Install Dependencies
Once the environment is active, install the required packages:

```bash
pip install -r requirements.txt
```

4. How to Run the Car
Launch the Simulator: Open the Udacity Simulator and select Autonomous Mode.

5. Run the Python Script: In your terminal (with venv active), run the drive.py script:

```bash
python drive.py
```
Watch it Drive: The car should now start driving itself in the simulator.

## Project Structure
drive.py: The script that connects the model to the simulator.

utils.py: Helper functions for image preprocessing and augmentation.

train.py / train_final.py: Scripts used to train the models.

requirements.txt: List of Python dependencies.

```
📦 
├─ IMG
├─ driving_log.csv
├─ drive.py
├─ fine_tune.py
├─ model_comparison.png
├─ models.py
├─ requirements.txt
├─ train.py
├─ utils.py
├─ NVIDIA_mode.h5
├─ CustomDeep_model.h5
├─ LeNet_model.h5
├─ ResNet50_model.h5
├─ VGG16_model.h5
├─ README.md
└─ .gitignore
```
