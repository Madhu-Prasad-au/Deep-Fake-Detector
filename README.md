Deepfake Detection using CNN + Grad-CAM

Overview:
This project detects whether a facial image is Real or AI-Generated (Deepfake) using a custom Convolutional Neural Network (CNN). It also integrates Explainable AI using Grad-CAM to visualize how the model makes decisions.

Objectives:

Classify images as Real or Fake
Improve performance using data augmentation
Evaluate using accuracy, loss, and confusion matrix
Use Grad-CAM for model interpretability

Technologies Used:
Python, PyTorch, NumPy, OpenCV, Matplotlib

Model Architecture:

Conv (3→32) + ReLU + MaxPool
Conv (32→64) + ReLU + MaxPool
Conv (64→128) + ReLU + MaxPool
Fully Connected Layer + Dropout
Output Layer (Sigmoid)

Training Details:

Image size: 224×224
Loss: Binary Cross Entropy
Optimizer: Adam

Explainable AI (Grad-CAM):
Grad-CAM generates heatmaps showing which regions of the image influenced the model’s prediction. This helps verify that the model focuses on meaningful facial features like eyes, skin texture, and boundaries, improving trust and transparency.

How to Run:

Install dependencies: pip install -r requirements.txt
Train model: python train.py
Predict: python predict.py --image path_to_image
Grad-CAM: python gradcam.py --image path_to_image

Future Improvements:

Real-time detection (YOLO)
Larger dataset
Web deployment (Flask/Streamlit)
More XAI techniques (LIME, SHAP)

Author:
Madhu Prasad
