# Iris Flower Classification using Support Vector Machine (SVM)

## Project Overview

This project implements a Support Vector Machine (SVM) classifier to predict the species of Iris flowers using the Iris dataset. The model is trained on four flower measurements—sepal length, sepal width, petal length, and petal width—to classify flowers into three species: Iris-setosa, Iris-versicolor, and Iris-virginica. The project demonstrates the complete machine learning workflow, including data preprocessing, model training, evaluation, prediction, and visualization.

---

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

---

## Libraries

```python
pandas
matplotlib
scikit-learn
```

---

## Dataset

The project uses the **Iris.csv** dataset containing 150 flower samples with the following features:

| Column | Description |
|---------|-------------|
| Id | Unique identifier |
| SepalLengthCm | Sepal length (cm) |
| SepalWidthCm | Sepal width (cm) |
| PetalLengthCm | Petal length (cm) |
| PetalWidthCm | Petal width (cm) |
| Species | Iris flower species |

---

## Methodology

The project follows these steps:

- Load the Iris dataset from a CSV file.
- Check for missing values and remove duplicate records.
- Remove the unnecessary **Id** column.
- Encode the target labels using LabelEncoder.
- Split the dataset into training and testing sets.
- Train a Support Vector Machine (SVM) classifier using a linear kernel.
- Evaluate the model using accuracy and a confusion matrix.
- Predict the species based on user-provided flower measurements.
- Visualize the confusion matrix and the number of support vectors for each species.

---

## Model Performance

The trained SVM model achieves high classification accuracy on the Iris dataset and effectively classifies flowers into their respective species.

Performance evaluation includes:

- Model Accuracy
- Confusion Matrix
- Support Vector Analysis

---

## Future Improvements

- Train the model using different SVM kernels such as RBF and Polynomial.
- Apply feature scaling to improve model performance.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate the model using Precision, Recall, and F1-Score.
- Implement cross-validation for more reliable performance evaluation.

---

## Author

**Britto Domnic Aro J**

Machine Learning Enthusiast | Python Developer | AI Learner
