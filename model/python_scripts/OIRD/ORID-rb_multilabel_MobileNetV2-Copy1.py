import os
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt
from tensorflow.keras import regularizers
from tensorflow.keras import mixed_precision
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

warnings.simplefilter(action='ignore', category=UserWarning)

Img_size = (224, 224)  # Image size for input
Batch_size = 32
Epochs = 100

Dir = '../../datasets/ORID-rb/'
Train_labels = '../../datasets/ORID-rb/train.csv'
Test_labels = '../../datasets/ORID-rb/test.csv'
Valid_labels = '../../datasets/ORID-rb/val.csv'

def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df['image_path'] = df['ID'].apply(lambda x: os.path.join(img_dir, x))
    return df

train_df = load_data(Train_labels, os.path.join(Dir, 'train'))
test_df = load_data(Test_labels, os.path.join(Dir, 'test'))
valid_df = load_data(Valid_labels, os.path.join(Dir, 'val'))

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,               
    width_shift_range=0.1,          
    height_shift_range=0.1,    
    shear_range=0.15, 
    zoom_range=0.1, 
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    preprocessing_function=lambda img: tf.image.adjust_gamma(
        tf.image.adjust_contrast(img, tf.random.uniform([], 0.8, 1.5))
    )
)

train_gen = datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col=train_df.columns[1:-1],
    target_size=Img_size,
    batch_size=Batch_size,
    class_mode="raw",
    subset="training"
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    test_df,
    x_col='image_path',
    y_col=test_df.columns[1:-1],
    target_size=Img_size,
    class_mode='raw',
    batch_size=Batch_size,
    shuffle=False
)

eval_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    valid_df,
    x_col='image_path',
    y_col=valid_df.columns[1:-1],
    target_size=Img_size,
    class_mode='raw',
    batch_size=Batch_size,
    shuffle=False
)

base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

for layer in base_model.layers[:-10]:
    layer.trainable = False
for layer in base_model.layers[-10:]:
    layer.trainable = True

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
x = Dropout(0.5)(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
outputs = Dense(8, activation="sigmoid")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

lr_callback = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', 
                                                    factor=0.5, 
                                                    patience=5, 
                                                    min_lr=1e-7)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=20, restore_best_weights=True
)

history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs,
    callbacks=[lr_callback, early_stop]
)

model.save("../trained_models (.keras)/ORID-rb_multilabel_MobileNetV2.keras")

def plot_training_history(history, save_path="training_history.png"):
    metrics = ['binary_accuracy', 'precision', 'recall', 'loss']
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

plot_training_history(history, save_path="history_ORID-rb_multilabel_MobileNetV2.png")
