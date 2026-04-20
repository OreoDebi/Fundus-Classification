import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy
import warnings
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

warnings.simplefilter(action='ignore', category=UserWarning)

# Set parameters
Img_size = (224, 224)  # Image size for input
Batch_size = 64
Epochs = 100
Base_model = 'MobileNetV2'  

# Setting path
Dir = '../../datasets/RFMiD_comb/'
Train_labels = '../../datasets/RFMiD_comb/train_labels.csv'
Test_labels = '../../datasets/RFMiD_comb/test_labels.csv'
Valid_labels = '../../datasets/RFMiD_comb/val_labels.csv'

# Convert integer labels to strings
def prepare_labels(df):
    df['Within Normal Limit (WNL)'] = df['Within Normal Limit (WNL)'].map({0: 'normal', 1: 'diseased'})
    return df

# Loading and preparing data
def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df['image_path'] = df['file'].apply(lambda x: os.path.join(img_dir, x))
    df = pd.DataFrame(df[['Within Normal Limit (WNL)','image_path']])
    df = prepare_labels(df)
    return df

train_df = load_data(Train_labels, os.path.join(Dir, 'train'))
test_df = load_data(Test_labels, os.path.join(Dir, 'test'))
valid_df = load_data(Valid_labels, os.path.join(Dir, 'val'))

# Data Augmentation
datagen = ImageDataGenerator(
    rescale=1./255,  # Normalize pixel values
    rotation_range=30,  # Random rotation up to 30 degrees
    width_shift_range=0.3,  # Horizontal shift
    height_shift_range=0.3,  # Vertical shift
    shear_range=0.2,  # Shearing transformations
    zoom_range=0.3,  # Random zoom
    horizontal_flip=True,  # Random horizontal flip
    brightness_range=[0.8, 1.2],  # Randomly adjust brightness (80%-120%)
    preprocessing_function=lambda img: tf.image.adjust_contrast(img, contrast_factor=1.5)  # Increase contrast
)

# Create generators for each dataset
train_gen = datagen.flow_from_dataframe(
    train_df,
    x_col='image_path',
    y_col='Within Normal Limit (WNL)',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    test_df,
    x_col='image_path',
    y_col='Within Normal Limit (WNL)',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size,
    shuffle=False
)

eval_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    valid_df,
    x_col='image_path',
    y_col='Within Normal Limit (WNL)',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size,
    shuffle=False
)

# Load Pre-trained Model
def get_base_model(base_model_name):
    if base_model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=Img_size + (3,))
    elif base_model_name == 'VGG16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=Img_size + (3,))
    elif base_model_name == 'MobileNetV2':
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=Img_size + (3,))
    else:
        raise ValueError("Unsupported model name")
    return base_model

base_model = get_base_model(Base_model)

# Add Custom Layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=x)

# Freeze base model layer
for layer in base_model.layers[:-10]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Model Definition and Training
# Training the model using `train_gen` and validate with `eval_gen`
history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs
)

# model = load_model("../trained_models (.keras)/RFMiD_1_binary.keras")
model.summary()

model.save("../trained_models (.keras)/RFMiD_comb_binary_MobileNetV2.keras")












