import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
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

Dir = '../../datasets/ORID/'
Train_labels = '../../datasets/ORID/train.csv'
Test_labels = '../../datasets/ORID/test.csv'
Valid_labels = '../../datasets/ORID/val.csv'

# Convert integer labels to strings
def prepare_labels(df):
    df['WNL'] = df['WNL'].map({0: 'normal', 1: 'diseased'})
    return df

# Balance the dataset by equalizing class sizes
def balance_classes(df):
    min_class_size = df['WNL'].value_counts().min()
    df_balanced = df.groupby('WNL').apply(lambda x: x.sample(n=min_class_size, random_state=42)).reset_index(drop=True)
    return df_balanced

# Loading and preparing data
def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df['image_path'] = df['ID'].apply(lambda x: os.path.join(img_dir, x))
    df = pd.DataFrame(df[['WNL', 'image_path']])
    df = prepare_labels(df)
    df = balance_classes(df)
    return df

train_df = load_data(Train_labels, os.path.join(Dir, 'train'))
test_df = load_data(Test_labels, os.path.join(Dir, 'test'))
valid_df = load_data(Valid_labels, os.path.join(Dir, 'val'))

# Data Augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,  
    width_shift_range=0.05,
    height_shift_range=0.05,
    shear_range=0.1,  
    zoom_range=0.05,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    preprocessing_function=lambda img: tf.image.adjust_contrast(img, contrast_factor=tf.random.uniform([], 0.8, 1.5))
)

# Create generators for each dataset
train_gen = datagen.flow_from_dataframe(
    train_df,
    x_col='image_path',
    y_col='WNL',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    test_df,
    x_col='image_path',
    y_col='WNL',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size,
    shuffle=False
)

eval_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    valid_df,
    x_col='image_path',
    y_col='WNL',
    target_size=Img_size,
    class_mode='binary',
    batch_size=Batch_size,
    shuffle=False
)

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=Img_size + (3,))

# Freeze base model layer
for layer in base_model.layers[:-10]:
    layer.trainable = False

# Add Custom Layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=x)

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Training the model using `train_gen` and validate with `eval_gen`
history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs
)

# model = load_model("../trained_models (.keras)/RFMiD_1_binary.keras")
model.summary()

model.save("../trained_models (.keras)/ORID_binary_MobileNetV2.keras")

# Plot Training History and Save as Image
def plot_training_history(history, save_path="training_history.png"):
    metrics = ['accuracy', 'precision', 'recall', 'loss']
    plt.figure(figsize=(12, 8))
    
    for i, metric in enumerate(metrics, 1):
        plt.subplot(2, 2, i)
        plt.plot(history.history[metric], label=f"Train {metric}")
        plt.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        plt.xlabel("Epochs")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.title(f"Training & Validation {metric.capitalize()}")
    
    plt.tight_layout()
    plt.savefig(save_path)

plot_training_history(history, save_path="history_ORID_binary_MobileNetV2.png")
