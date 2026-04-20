import os
import os
import pandas as pd
import numpy as np
import tensorflow as tf
import warnings
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras.models import Sequential

warnings.simplefilter(action='ignore', category=UserWarning)

# Set parameters
Img_size = (224, 224)  # Image size for input
Batch_size = 64
Epochs = 100

# Setting path
Dir = '../../datasets/RFMiD_comb/'
Train_labels = '../../datasets/RFMiD_comb/train_labels.csv'
Test_labels = '../../datasets/RFMiD_comb/test_labels.csv'
Valid_labels = '../../datasets/RFMiD_comb/val_labels.csv'

#loading and preparing data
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

train_df = load_data(Train_labels, Dir)
test_df = load_data(Test_labels, Dir)
valid_df = load_data(Valid_labels, Dir)

#Data Augmentation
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

# Training generator
train_gen = datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col=train_df.columns[:-1],  # All disease columns
    target_size=Img_size,  # Adjust size for your model
    batch_size=Batch_size,
    class_mode="raw",  # For multi-label classification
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

# Load pre-trained model
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Freeze the first 100 layers:
for layer in base_model.layers[:100]:
    layer.trainable = False

# Functional API Model
inputs = tf.keras.Input(shape=(224, 224, 3))  # Define input layer
x = base_model(inputs, training=False)  # Pass input through base model
x = GlobalAveragePooling2D()(x)  # Pooling layer
x = Dense(128, activation="relu")(x)  # Fully connected layer
outputs = Dense(29, activation="sigmoid")(x)  # Output layer for multi-label classification

# Create the model
model = Model(inputs, outputs)

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Summary
model.summary()

history = model.fit(
    train_gen,
    validation_data=eval_gen,
    epochs=Epochs
)

model.save("../trained_models (.keras)/RFMiD_comb_multilabel_MobileNetV2.keras")

# Evaluate on the test set
test_loss, test_accuracy = model.evaluate(test_gen)
print(f"Test Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

# Predict probabilities on the test dataset
y_pred_probs = model.predict(test_gen)  # Predicted probabilities
y_true = test_gen.labels  # Ground truth labels

# Convert probabilities to binary predictions (0 or 1)
# We set the threshold rather low, as it is more important to recognize existing diseases than to avoid making false positive predictions.
threshold = 0.3  
y_pred = (y_pred_probs > threshold).astype(int)

# Classification report for each class
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=test_df.columns[:-1]))



