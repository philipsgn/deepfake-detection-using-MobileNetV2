#  DeepFake Detection using MobileNetV2

##  Overview
This project focuses on detecting deepfake videos using **MobileNetV2** as the backbone model.  
The **Celeb-DF v2** dataset is used, and the pipeline includes frame extraction, preprocessing, model training, and evaluation.

---

## Main Libraries Used
- TensorFlow / Keras  
- ONNX Runtime  
- OpenCV  
- NumPy, Pandas  
- Scikit-learn  
- Matplotlib, Seaborn  
- tqdm  

---

##  Dataset
- **Celeb-DF v2**: A high-quality deepfake video dataset.
- Videos are converted into frames for training.
- Face/frame extraction is performed using **ONNX models**.

---

## Preprocessing
- Extract frames from videos
- Resize frames to **(160 × 160)** for MobileNetV2
- Normalize pixel values
- Handle class imbalance using **resampling** or **class weights**
- Data augmentation using `ImageDataGenerator`

---

##  Model Architecture
- **Base Model**: MobileNetV2 (pretrained on ImageNet)
- **Custom Top Layers**:
  - GlobalAveragePooling2D
  - Dense layers with BatchNormalization and Dropout
- **Output Layer**:
  - 1 neuron (Binary Classification: Real vs Fake)

**Training Configuration**:
- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Regularization: L2 Weight Decay

---

##  Training
- Dataset split into **Train / Validation / Test**
- Techniques for handling class imbalance:
  - Class weights
  - Resampling
- Callbacks:
  - ModelCheckpoint
  - EarlyStopping
  - ReduceLROnPlateau

---

##  Evaluation
Evaluation is performed using:
- Accuracy
- F1-score
- ROC-AUC
- Confusion Matrix visualization
- ROC Curve plotting

---

##  Conclusion
This project demonstrates an end-to-end deepfake detection pipeline using a lightweight CNN model, from data preprocessing and training to comprehensive evaluation.



