import os
import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import warnings
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dropout, BatchNormalization
from tensorflow.keras import mixed_precision
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras.models import Sequential

warnings.simplefilter(action='ignore', category=UserWarning)

Img_size = (224, 224)  # Image size for input
Batch_size = 64
Epochs = 100

Dir = '../../datasets/RFMiD_C15/'
Train_labels = '../../datasets/RFMiD_C15/train.csv'
Test_labels = '../../datasets/RFMiD_C15/test.csv'
Valid_labels = '../../datasets/RFMiD_C15/val.csv'

def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df = df[df["WNL"] != 1]

    df.drop("WNL", axis=1, inplace=True)

    df['image_path'] = df['ID'].apply(lambda x: os.path.join(img_dir, x))
    return df

train_df = load_data(Train_labels, os.path.join(Dir, 'train'))
test_df = load_data(Test_labels, os.path.join(Dir, 'test'))
valid_df = load_data(Valid_labels, os.path.join(Dir, 'val'))

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    preprocessing_function=lambda img: tf.image.adjust_contrast(img, contrast_factor=1.5)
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

inputs = tf.keras.Input(shape=(224, 224, 3))

x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.2)(x)

x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.3)(x)

x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.4)(x)

x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.4)(x)

x = GlobalAveragePooling2D()(x)

x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)

x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)
outputs = Dense(15, activation='sigmoid')(x)

model = Model(inputs, outputs)

def tversky_loss(alpha=0.3, beta=0.7):
    def loss(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_true = tf.keras.backend.flatten(y_true)
        y_pred = tf.keras.backend.flatten(y_pred)

        tp = tf.keras.backend.sum(y_true * y_pred)
        fp = tf.keras.backend.sum((1 - y_true) * y_pred)
        fn = tf.keras.backend.sum(y_true * (1 - y_pred))

        tversky_index = (tp + epsilon) / (tp + alpha * fp + beta * fn + epsilon)
        return 1 - tversky_index
    return loss

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=tversky_loss(),
    metrics=[
        "accuracy", 
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs
)

model.save("../trained_models (.keras)/RFMiD_C15_multilabel_CustomCNN.keras")

test_loss, test_accuracy = model.evaluate(test_gen)
print(f"Test Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

y_pred_probs = model.predict(test_gen)
y_true = test_gen.labels

# We set the threshold rather low, as it is more important to recognize existing diseases than to avoid making false positive predictions.
threshold = 0.3  
y_pred = (y_pred_probs > threshold).astype(int)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=test_df.columns[:-1]))
