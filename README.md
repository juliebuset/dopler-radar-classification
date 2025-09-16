# Doppler Radar Object Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange?logo=tensorflow&logoColor=white)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green)]()

## Overview
This project implements **object classification (Cars, Drones, People)** using **Doppler radar images** and a **Convolutional Neural Network (CNN)**.

Each radar sample is represented as an **11×61 intensity matrix**, capturing Doppler information over time and frequency. Automated classification is essential for tasks such as surveillance, autonomous navigation, and drone detection.

> **Dataset:** Implemented on **Kaggle** using [Real Doppler Radar Database](https://www.kaggle.com/datasets/iroldan/real-doppler-raddar-database) with **17,485 labeled matrices**.

---

## Dataset
The dataset contains radar matrices labeled into three categories:

| Class   | Description |
|---------|-------------|
| **Cars**   | Radar signatures of moving cars, 5,720 examples. |
| **Drones** | Radar signatures of drones, 5,065 examples. |
| **People** | Radar signatures of people walking/running, 6,700 examples. |

> Note: Each example is a 11×61 matrix of intensity values. The dataset is relatively balanced, suitable for CNN training.

---

## Project Structure

1. **Data Loading & Preprocessing**
   - CSV matrices loaded and stacked into arrays
   - **Min-Max normalization** per sample
   - **One-hot encoding** of labels
   - Reshaped to `(samples, 11, 61, 1)` for CNN input

2. **CNN Model**
   - 2 convolution + max pooling blocks
   - Flatten + Dense layer (128 neurons, ReLU)
   - Output layer: 3 neurons, softmax activation
   - Optimizer: Adam, Loss: categorical_crossentropy

3. **Training**
   - Epochs: 15
   - Batch size: 64
   - Validation split: 20%
   - Shuffle enabled

4. **Evaluation**
   - Metrics: **Accuracy, Precision, Recall, F1-score**
   - Confusion matrix and training curves plotted for analysis

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 95.34% |
| Weighted Precision | 95.71% |
| Weighted Recall | 95.34% |
| Weighted F1-score | 95.37% |

**Insights:**
- The model is highly accurate for **People**.
- Minor confusion exists between **Cars** and **Drones**.
- Overall, CNN achieves strong and balanced multi-class classification.

---

## Visual Preview

![Sample Radar Image](https://via.placeholder.com/300x150.png?text=Radar+Sample)  
*Example of a normalized radar Doppler matrix.*

---

## Future Improvements
- **Deeper CNN / Transfer Learning:** Improve feature extraction.
- **Data augmentation:** Noise, shifts, frequency transforms.
- **Ensemble methods:** Combine CNN with other classifiers.
- **Dedicated test set:** Evaluate performance beyond validation split.

---

## Usage

1. Clone the repo:  
```bash
git clone <repo_url>
```

2. Run the notebook **`doppler_radar_cnn.ipynb`** to:

- Load and preprocess data
- Train and evaluate the CNN
- Visualize results

---

## Dependencies

- Python 3.8+
- TensorFlow / Keras
- NumPy
- pandas
- matplotlib
- scikit-learn

---

## License

This project is licensed under the [MIT License](LICENSE).
