# Project Title  
**SkyView Classifier: A Study of Deep Architectures on Aerial Landscapes**  
COMP9517: Computer Vision Project – Term 1, 2025

# Overview  
This project investigates deep learning architectures for aerial scene classification using the SkyView dataset. It compares convolutional models such as ResNet18, SE-ResNet50 and EfficientNet-B0 with the transformer-based Vision Transformer (ViT). The focus is on evaluating classification performance, model robustness and interpretability using Grad-CAM.

We also explored traditional machine learning models including KNN, SVM and Random Forest using handcrafted features like SIFT, ORB and LBP to establish performance baselines. However, deep learning models were the primary focus due to their ability to learn spatial and semantic patterns from high-resolution aerial images.

In addition to classification, we included an object detection experiment using YOLOv11 to assess how detection architectures respond to aerial landscape categories. We simulated bounding boxes based on class-level positions and tested YOLOv11’s capability to identify and label regions under synthetic spatial assumptions.

We used Grad-CAM to interpret model decisions by highlighting image regions that influenced predictions. Robustness was tested through class imbalance, added noise and partial occlusion to evaluate model consistency in varied conditions.

The SkyView dataset includes 15 classes covering natural scenes such as forest, desert and river, and man-made structures like airport, residential and highway areas. Each class contains 800 images of size 256×256. This project presents a comprehensive analysis of deep learning methods for aerial scene understanding with classification, detection and explainability included in one workflow.

# Files Included  
- `notebook_1_dl_models.ipynb`: Main notebook for loading data, training models and evaluating performance.  
- `notebook_2_ml_methods.ipynb`: Notebook for training traditional ML classifiers using handcrafted features.  
- `notebook_3_gradcam_analysis.ipynb`: Notebook for visualising model attention using Grad-CAM and distortion.  
- `notebook_4_yolo11.ipynb`: Implementation of YOLOv11 for aerial scene object detection.  
- `notebook_5_imbalanced_classification.ipynb`: Notebook for exploring imbalanced classification problems.  
- `README.md`: Description of project structure, usage instructions and acknowledgements.

# Dataset  
- Dataset: Aerial Landscapes  
- Classes: 15  
- Images per class: 800  
- Image size: 256×256  
- Format: Images organized in folders named after their classes  
- Dataset path used in training:  
  `/kaggle/input/comp9517-project/Aerial_Landscapes`

# Environment and Dependencies  
All notebooks are designed to run in the **Kaggle** or **Google Colab** environments with GPU enabled.

## Core Libraries
- `torch`, `torchvision`: model development, training, data handling  
- `timm`: for loading pretrained models like ResNet, SE-ResNet, EfficientNet and ViT  
- `torchmetrics`: evaluation metrics including accuracy, precision, recall, F1-score, AUC  
- `scikit-learn`: confusion matrix, classification report, stratified split  
- `cv2` (OpenCV), `PIL`: image reading and preprocessing  
- `matplotlib`, `seaborn`: visualisation of performance and data  
- `pandas`, `numpy`: data manipulation  
- `tqdm`: training progress bar  
- `comet_ml`: experiment tracking (used in YOLO and imbalance experiments)  
- `albumentations`: used for augmentation in imbalance classification

## Setup  
- No manual installation is needed on Kaggle.  
- For Colab, run the first cell to install missing packages like `ultralytics`, `comet_ml`, `albumentations`.

## Note  
For full compatibility, use the provided `requirements.txt` if running locally.

# Instructions to Run the Code  
## notebook_1_dl_models.ipynb  
1. Open the notebook in Kaggle.  
2. Set dataset path to `/kaggle/input/comp9517-project/Aerial_Landscapes`.  
3. Run all cells in order to:  
   - Load data and apply image transformations  
   - Train ResNet18, SE-ResNet50, EfficientNet-B0 and ViT  
   - Evaluate using accuracy, precision, recall, F1, AUC  
   - Plot training metrics

## notebook_2_ml_methods.ipynb  
1. Open the notebook in Kaggle.  
2. Set dataset path to `/kaggle/input/comp9517-project/Aerial_Landscapes`.  
3. Run all cells in order to:  
   - Extract features using SIFT, LBP and ORB  
   - Train ML classifiers: KNN, SVM, Random Forest  
   - Evaluate and compare accuracy and confusion matrix

## notebook_3_gradcam_analysis.ipynb  
1. Open the notebook in Kaggle or Colab.  
2. Load trained model weights from DL experiments.  
3. Run the Grad-CAM pipeline to visualize decision-focused regions.

## notebook_4_yolo11.ipynb  
1. Open in Google Colab for best GPU performance.  
2. Adjust file paths and load synthetic bounding box data.  
3. Run the notebook to perform training and test detection outputs.

## notebook_5_imbalanced_classification.ipynb  
1. Run in Google Colab.  
2. Modify imbalance parameters to apply resampling, augmentation, reweighting or loss change.  
```python
# imbalance params
resample = "oversample" # @param ["None", "oversample", "SMOTE"]
augmentation = False # @param {"type":"boolean"}
reweight = True # @param {"type":"boolean"}
loss_type = 'focal_loss' # @param ["cross_entropy", "focal_loss"]
```
3. Add Comet API key where prompted.  
4. Adjust file paths depending on your drive or local structure.

# Structure and Design  
## Deep Learning  
- Setup and configuration  
- Data loading and splitting  
- Preprocessing and normalization  
- Model definition and training  
- Evaluation with metrics and plots  
- Visualisation using Grad-CAM

## Machine Learning  
- Feature extraction with SIFT, ORB, LBP  
- Classifier setup and training  
- Confusion matrix and performance comparison

## YOLO and Imbalanced Classification  
- Synthetic bounding box generation  
- Augmentation and sampling for imbalance  
- Reweighting and custom loss for robustness  
- Evaluation under class imbalance, noise and occlusion

# Acknowledgement of External Code  
- Pretrained model loading via `timm`:  
  https://github.com/huggingface/pytorch-image-models  
- Grad-CAM visualisation from Jacob Gildenblat’s open-source code:  
  https://github.com/jacobgil/pytorch-grad-cam  
- YOLOv11 code adapted from Ultralytics YOLOv8 repo:  
  https://github.com/ultralytics/ultralytics  
- Imbalance augmentation techniques inspired by:  
  https://github.com/scikit-learn-contrib/imbalanced-learn  
  https://github.com/albumentations-team/albumentations  

All core training, preprocessing, evaluation and visualisation pipelines were written from scratch as part of this project.

# Notes  
All models used pretrained weights. We used uniform training hyperparameters across models to ensure fair comparison. Results were validated using stratified data splits, fixed random seeds and consistent metrics.

