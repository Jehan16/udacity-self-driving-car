# udacity-self-driving-car

# Self-Driving Car using Convolutional Neural Networks

This project implements a Convolutional Neural Network (CNN) to drive a car autonomously in the Udacity Self-Driving Car Simulator. [cite_start]The model is trained on data collected from the simulator and uses deep learning techniques to predict steering angles based on road images[cite: 4, 6, 24].

## 📋 Prerequisites

- **Python 3.10** (Strictly required for compatibility with TensorFlow 2.15 and the Simulator)
- [cite_start]**Udacity Self-Driving Car Simulator**: [Download Here](https://github.com/udacity/self-driving-car-sim)

## 📥 Dataset & Pre-trained Models

**[📂 Click Here to Download Dataset & Models (Google Drive)](https://drive.google.com/drive/folders/1XmG-6fZI0Glb_TFGANBxxQTURMoiPgnd?usp=sharing)**

- **Dataset:** Contains the `IMG` folder and `driving_log.csv`.
- **Models:** Contains heavy `.h5` files that were too large for this repository.
- **Instruction:** Download the `IMG` folder and place it in the root directory of this project before training.

---

```bash
2. Set Up Virtual Environment (venv)
Open your terminal/command prompt in the project folder and run the commands for your OS.

Windows:

PowerShell

# Create venv specifically with Python 3.10
py -3.10 -m venv venv

# Activate the environment
.\venv\Scripts\activate
Mac / Linux:

Bash

# Create venv
python3.10 -m venv venv

# Activate the environment
source venv/bin/activate
(You will know it worked when you see (venv) at the start of your command line).

3. Install Dependencies
Once the environment is active, install the required packages:

Bash

pip install -r requirements.txt
🚗 How to Run the Car
Launch the Simulator: Open the Udacity Simulator and select Autonomous Mode.

Run the Python Script: In your terminal (with venv active), run the drive.py script:

Bash

python drive.py NVIDIA_Final.h5
Watch it Drive: The car should now start driving itself in the simulator.

📂 Project Structure
drive.py: The script that connects the model to the simulator.

utils.py: Helper functions for image preprocessing and augmentation.

train.py / train_final.py: Scripts used to train the models.

requirements.txt: List of Python dependencies.

🔗 References

Simulator: Udacity Self-Driving Car Simulator


Paper: End to End Learning for Self-Driving Cars (NVIDIA)
```
