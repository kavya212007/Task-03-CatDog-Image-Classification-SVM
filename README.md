# Task 03: Cat vs Dog Image Classification using SVM

## 📌 Overview

This project implements a **Support Vector Machine (SVM)** classifier to distinguish between **cats and dogs** using image data. Images are preprocessed by resizing, converting to grayscale, and flattening into feature vectors before training the model.

## 🎯 Objective

* Build an image classification model using SVM.
* Preprocess image data for machine learning.
* Evaluate model performance using accuracy, a classification report, and a confusion matrix.

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* OpenCV
* Matplotlib
* Seaborn
* Scikit-learn

## 📂 Project Structure

```
Task-03-CatDog-SVM/
│── PetImages/
│   ├── Cat/
│   └── Dog/
│── cat_dog_svm.py
│── requirements.txt
│── README.md
│── confusion_matrix.png
└── svm_predictions.csv
```

## 🚀 Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

```bash
python cat_dog_svm.py
```

## 📊 Output

The project generates:

* Model accuracy
* Classification report
* Confusion matrix (`confusion_matrix.png`)
* Prediction results (`svm_predictions.csv`)

## 📈 Model Workflow

1. Load cat and dog images.
2. Resize images to 64×64 pixels.
3. Convert images to grayscale.
4. Flatten images into feature vectors.
5. Split the dataset into training and testing sets.
6. Standardize the features.
7. Train an SVM classifier.
8. Evaluate the model using accuracy and a confusion matrix.

## 📚 Dataset

Microsoft Cats vs Dogs Dataset (PetImages)

## 👩‍💻 Author

**Kavya Aparala**
