## Instructions to train the model
### Multi-label Ocular Disease Classification using MobileNetV2

#### 📋 Prerequisites
- Python 3.8+
- TensorFlow 2.10+
- NVIDIA GPU with CUDA support (recommended)
- 16GB+ RAM
- pandas
- scikit-learn
- OpenCV

#### Install Dependencies to built the model
```bash
pip install -r requirements_model.
```

#### Dataset : 
https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k

#### 🚀 Training the Model
1. Prepare dataset CSV files with columns:
filename,N,D,G,C,A,H,M,O

3. Start training:
```bash
python ODIR_final.ipynb  # For Jupyter execution
```
#### Training Parameters:
- Epochs: 20
- Batch Size: 32
- Image Size: 224x224
- Learning Rate: 1e-4
- Augmentation: Rotation, flipping, zoom, brightness adjustment

#### 🧠 Model Architecture
Base Model: MobileNetV2 (pretrained on ImageNet)
Added Layers:
- Flatten
- Dense(256, ReLU) with L2 regularization
- Batch Normalization
- Dense(128, ReLU) with L2 regularization
- Dropout(0.2)
- Output(7, softmax)

#### This is example for the ODIR_final script we can play with parameters or even try with importing different models.
