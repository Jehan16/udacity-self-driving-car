from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Convolution2D, Flatten, Dense, Dropout, MaxPooling2D, Lambda, BatchNormalization, Input
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.optimizers import Adam

# --- Custom Model 1: LeNet-5 Modified ---
def model_lenet():
    model = Sequential()
    # Normalize inside the model if not done in preprocessing, but we did it there. 
    # Input shape matches our preprocessed image (66, 200, 3)
    model.add(Lambda(lambda x: x, input_shape=(66, 200, 3)))
    model.add(Convolution2D(6, (5, 5), activation="relu"))
    model.add(MaxPooling2D())
    model.add(Convolution2D(16, (5, 5), activation="relu"))
    model.add(MaxPooling2D())
    model.add(Flatten())
    model.add(Dense(120))
    model.add(Dense(84))
    model.add(Dense(1)) # Regression output
    return model

# --- Custom Model 2: NVIDIA Architecture ---
def model_nvidia():
    model = Sequential()
    model.add(Lambda(lambda x: x, input_shape=(66, 200, 3)))
    model.add(Convolution2D(24, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(36, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(48, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Convolution2D(64, (3, 3), activation='elu'))
    model.add(Convolution2D(64, (3, 3), activation='elu'))
    model.add(Flatten())
    model.add(Dropout(0.5)) # Regularization
    model.add(Dense(100, activation='elu'))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))
    return model

# --- Custom Model 3: Deep Custom w/ Batch Normalization ---
def model_custom_deep():
    model = Sequential()
    model.add(Lambda(lambda x: x, input_shape=(66, 200, 3)))
    model.add(Convolution2D(32, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())
    
    model.add(Convolution2D(64, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())
    
    model.add(Convolution2D(128, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())
    
    model.add(Flatten())
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1))
    return model

# --- Transfer Learning 1: VGG16 ---
def model_vgg16():
    # Load VGG16 base, exclude top dense layers
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(66, 200, 3))
    
    # Freeze base layers so we don't destroy pre-trained weights
    for layer in base_model.layers:
        layer.trainable = False 
    
    # Add custom head for regression
    x = Flatten()(base_model.output)
    x = Dense(100, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(50, activation='relu')(x)
    output = Dense(1)(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    return model

# --- Transfer Learning 2: ResNet50 ---
def model_resnet():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(66, 200, 3))
    
    for layer in base_model.layers:
        layer.trainable = False
        
    x = Flatten()(base_model.output)
    x = Dense(100, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1)(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    return model