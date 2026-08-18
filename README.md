# Helmet Detection System using MobileNetV2

This repository contains a deep learning-based Helmet Detection system designed to identify whether individuals are wearing safety helmets. The model is built using transfer learning with **MobileNetV2** as the base feature extractor, implemented in TensorFlow/Keras.

## Project Structure
- `fieldproject helmett detection.ipynb`: Jupyter notebook containing the full pipeline, including dataset loading, data augmentation, model training, evaluation, and visualization.
- `.gitignore`: Standard gitignore file configuration to exclude unnecessary cache, temporary, or virtual environment files.

## Dataset & Classes
The dataset is structured into `train`, `val`, and `test` directories. The model performs 3-class classification:
1. **Helmet** (Class index `0`)
2. **Person_no_helmet** (Class index `1`)
3. **no_person** (Class index `2`)

## Architecture & Training
- **Base Model**: MobileNetV2 (pretrained on ImageNet, frozen base weights)
- **Classification Head**:
  - Global Average Pooling 2D
  - Dense layer (128 units, ReLU activation)
  - Dropout layer for regularization
  - Dense output layer (3 units, Softmax activation)
- **Data Augmentation**: 
  - Rotation, width/height shifts, zoom, shear, horizontal flips, and brightness adjustments are applied to the training dataset using `ImageDataGenerator` to improve generalization.
- **Optimization**: Adam optimizer with categorical cross-entropy loss.
- **Callbacks**: Early stopping and model checkpointing to save the best weights.

## Getting Started

### Prerequisites
Make sure you have Python installed, along with the following packages:
```bash
pip install tensorflow numpy matplotlib jupyter
```

### Running the Project
1. Open the Jupyter Notebook:
   ```bash
   jupyter notebook "fieldproject helmett detection.ipynb"
   ```
2. Set the correct dataset paths in the second cell:
   ```python
   train_dir = r"C:\helmets\Helmet_Dataset\train"
   val_dir   = r"C:\helmets\Helmet_Dataset\val"
   test_dir  = r"C:\helmets\Helmet_Dataset\test"
   ```
3. Execute all cells to train the model and visualize results.
