import os
import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import warnings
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

Dir = '../../datasets/RFMiD_comb/'
Train_labels = '../../datasets/RFMiD_comb/train_labels.csv'
Test_labels = '../../datasets/RFMiD_comb/test_labels.csv'
Valid_labels = '../../datasets/RFMiD_comb/val_labels.csv'

def load_data(csv_file, img_dir):
    df = pd.read_csv(csv_file)
    df = df[df["Within Normal Limit (WNL)"] != 1]
    rare = [ 'Branch Retinal Artery Occlusion (BRAO)',
             'Central Retinal Artery Occlusion (CRAO)',
             'Choroidal Folds (CF)',
             'Collateral (CL)',
             'Coloboma (CB)',
             'Cotton Wool Spots (CWS)',
             'Cysticercosis (CSC)',
             'Cystoid Macular Edema (CME)',
             'Giant Retinal Tear (GRT)',
             'Haemorrhagic Retinopathy (HR)',
             'Hemorrhagic Pigment Epithelial Detachment (HPED)',
             'Hypertensive Retinopathy (HTR/HTN)',
             'Idiopathic Intracranial Hypertension (IIH)',
             'Macular Edema (ME)',
             'Microaneurysm (MCA)',
             'Myelinated Nerve Fibers (MNF)',
             'Neovascularization (NV/CNV)',
             'Optic Disc Pit Maculopathy (ODPM/OPDM)',
             'Optic Neuritis (ON)',
             'Plaque (PLQ)',
             'Preretinal Hemorrhage (PRH)',
             'Retinal Detachment (RD)',
             'Retinal Holes (RHL)',
             'Retinal Tears (RTR)',
             'Silicone Oil-Filled Eye (SOFE)',
             'Tilted Disc (TD)',
             'Vasculitis (VS)',
             'Vitreous Hemorrhage (VH)']
    
    df["Others"] = df[rare].sum(axis=1).clip(upper=1)
    df['image_path'] = df['file'].apply(lambda x: os.path.join(img_dir, x))
    
    df.drop(['file','Within Normal Limit (WNL)','Branch Retinal Artery Occlusion (BRAO)',
             'Central Retinal Artery Occlusion (CRAO)',
             'Choroidal Folds (CF)',
             'Collateral (CL)',
             'Coloboma (CB)',
             'Cotton Wool Spots (CWS)',
             'Cysticercosis (CSC)',
             'Cystoid Macular Edema (CME)',
             'Giant Retinal Tear (GRT)',
             'Haemorrhagic Retinopathy (HR)',
             'Hemorrhagic Pigment Epithelial Detachment (HPED)',
             'Hypertensive Retinopathy (HTR/HTN)',
             'Idiopathic Intracranial Hypertension (IIH)',
             'Macular Edema (ME)',
             'Microaneurysm (MCA)',
             'Myelinated Nerve Fibers (MNF)',
             'Neovascularization (NV/CNV)',
             'Optic Disc Pit Maculopathy (ODPM/OPDM)',
             'Optic Neuritis (ON)',
             'Plaque (PLQ)',
             'Preretinal Hemorrhage (PRH)',
             'Retinal Detachment (RD)',
             'Retinal Holes (RHL)',
             'Retinal Tears (RTR)',
             'Silicone Oil-Filled Eye (SOFE)',
             'Tilted Disc (TD)',
             'Vasculitis (VS)',
             'Vitreous Hemorrhage (VH)'],axis=1,inplace=True)
    #df = prepare_labels(df)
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
    y_col=train_df.columns[:-1],
    target_size=Img_size,
    batch_size=Batch_size,
    class_mode="raw",
    subset="training"
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    test_df,
    x_col='image_path',
    y_col=test_df.columns[:-1],
    target_size=Img_size,
    class_mode='raw',
    batch_size=Batch_size,
    shuffle=False
)

eval_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    valid_df,
    x_col='image_path',
    y_col=valid_df.columns[:-1],
    target_size=Img_size,
    class_mode='raw',
    batch_size=Batch_size,
    shuffle=False
)

base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

for layer in base_model.layers[:-15]:  
    layer.trainable = False
for layer in base_model.layers[-15:]:  
    layer.trainable = True

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation="relu")(x)
x = BatchNormalization()(x)  # as stabilizer
x = Dropout(0.5)(x)  # to avoid overfitting
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
outputs = Dense(29, activation="sigmoid")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=tf.keras.losses.BinaryCrossentropy()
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

model.save("../trained_models (.keras)/RFMiD_comb_multilabel_ResNet50.keras")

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
