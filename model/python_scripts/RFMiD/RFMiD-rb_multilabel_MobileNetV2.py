import os
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt
import keras
from tensorflow.keras import regularizers
from tensorflow.keras import mixed_precision
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

class PerClassRecallCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, label_names):
        self.validation_data = validation_data
        self.label_names = label_names

    def on_epoch_end(self, epoch, logs=None):
        # Vorhersagen für die Validierungsdaten berechnen
        y_pred = self.model.predict(self.validation_data, verbose=0)
        y_true = self.validation_data.labels  # Wahre Labels
        
        # Threshold für binäre Klassifikation setzen
        y_pred_bin = (y_pred > 0.5).astype(int)
        
        # Recall pro Klasse berechnen
        recalls = recall_score(y_true, y_pred_bin, average=None)
        
        # Ausgabe der Recall-Werte pro Klasse
        print(f"\nEpoch {epoch + 1}: Recall pro Klasse:")
        for label, recall in zip(self.label_names, recalls):
            print(f"{label}: {recall:.4f}")

class CustomRecallF1Callback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data):
        super().__init__()
        self.validation_data = validation_data  # Generator als Input

    def on_epoch_end(self, epoch, logs=None):
        # Vorhersagen und Labels sammeln
        y_true_list = []
        y_pred_list = []

        for batch_x, batch_y in self.validation_data:
            y_true_list.append(batch_y)
            y_pred_list.append(self.model.predict(batch_x, verbose=0))  # Keine Ausgabe während der Vorhersage
            
            if len(y_true_list) * self.validation_data.batch_size >= self.validation_data.n:
                break  # Stoppen, wenn alle Validierungsdaten durchlaufen wurden

        # Alle Batches zu einem einzigen Array zusammenfügen
        y_true = np.vstack(y_true_list)
        y_pred = np.vstack(y_pred_list)

        # Schwellenwert für Klassifikation
        threshold = 0.5
        y_pred_binary = (y_pred > threshold).astype(int)

        recall_list = []

        for i in range(len(y_true)):
            true_pos = np.sum((y_pred_binary[i] == 1) & (y_true[i] == 1))
            false_neg = np.sum((y_pred_binary[i] == 0) & (y_true[i] == 1))

            recall = true_pos / (true_pos + false_neg + 1e-8)  # Vermeidung von Division durch 0
            recall_list.append(recall)

        # Durchschnittlicher Recall berechnen
        avg_recall = np.mean(recall_list)

        # F1-Score berechnen
        avg_precision = np.mean([np.sum((y_pred_binary[i] == 1) & (y_true[i] == 1)) / 
                                 (np.sum(y_pred_binary[i] == 1) + 1e-8) 
                                 for i in range(len(y_true))])

        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall + 1e-8)

        print(f'\nEpoch {epoch+1} - Recall: {avg_recall:.4f}, F1-Score: {f1_score:.4f}')

warnings.simplefilter(action='ignore', category=UserWarning)

Img_size = (224, 224)  # Image size for input
Batch_size = 32
Epochs = 100

Dir = '../../datasets/RFMiD-rb/'
Train_labels = '../../datasets/RFMiD-rb/train.csv'
Test_labels = '../../datasets/RFMiD-rb/test.csv'
Valid_labels = '../../datasets/RFMiD-rb/val.csv'

def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df['image_path'] = df['ID'].apply(lambda x: os.path.join(img_dir, x))
    return df

train_df = load_data(Train_labels, os.path.join(Dir, 'train'))
test_df = load_data(Test_labels, os.path.join(Dir, 'test'))
valid_df = load_data(Valid_labels, os.path.join(Dir, 'val'))

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,               
    width_shift_range=0.2,          
    height_shift_range=0.2,    
    shear_range=0.15, 
    zoom_range=0.2, 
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

#for layer in base_model.layers:
#    layer.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
x = Dropout(0.5)(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
outputs = Dense(14, activation="sigmoid")(x)

# ideas: visualize images after augmentation to see whether augmention is shit, print out recall for each class instead of mean recall and see which class performs well

def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)  # Stabilisierung der Logarithmen
        bce = y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred)
        loss = -alpha * (1 - y_pred) ** gamma * y_true * tf.math.log(y_pred) \
               - (1 - alpha) * y_pred ** gamma * (1 - y_true) * tf.math.log(1 - y_pred)
        return tf.reduce_mean(loss)
    return loss

def tversky_loss(alpha=0.7, beta=0.3):
    def loss(y_true, y_pred):
        y_pred = K.clip(y_pred, 1e-8, 1 - 1e-8)  # Vermeidung von NaN-Werten

        tp = K.sum(y_true * y_pred, axis=-1)
        fn = K.sum(y_true * (1 - y_pred), axis=-1)
        fp = K.sum((1 - y_true) * y_pred, axis=-1)

        tversky_index = tp / (tp + alpha * fn + beta * fp)
        return 1 - tversky_index  # Loss ist 1 - Tversky Index

    return loss

model = Model(inputs, outputs)
#model = keras.models.load_model(
#    "../trained_models (.keras)/RFMiD-rb_multilabel_MobileNetV2.keras",
#    custom_objects={"custom_loss": focal_loss}
#)

for layer in model.layers:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),
    loss=tversky_loss(),
    metrics=["accuracy"]
)

model.summary()

lr_callback = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', 
                                                    factor=0.5, 
                                                    patience=5, 
                                                    min_lr=1e-7)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=20, restore_best_weights=True
)

label_names = list(train_df.columns[1:])

recall_callback = PerClassRecallCallback(validation_data=eval_gen, label_names=label_names)
f1_callback = CustomRecallF1Callback(validation_data=eval_gen)

history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs,
    callbacks=[recall_callback, f1_callback, lr_callback, early_stop]
)

model.save("../trained_models (.keras)/RFMiD-rb_multilabel_MobileNetV2.keras")

def plot_training_history(history, save_path="training_history.png"):
    metrics = ['accuracy', 'loss']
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

plot_training_history(history, save_path="history_RFMiD-rb_multilabel_MobileNetV2.png")
