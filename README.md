# ft_linear_regression – Car Price Predictor

A simple machine learning project that implements **linear regression from scratch** using **gradient descent** to predict car prices based on mileage.

This project is part of the 42 school curriculum and introduces the fundamentals of supervised learning, optimization, and data normalization without using machine learning libraries.

---

# Table of Contents

- [Overview](#overview)
- [How Linear Regression Works](#how-linear-regression-works)
- [Hypothesis Function](#hypothesis-function)
- [Gradient Descent](#gradient-descent)
- [Feature Normalization](#feature-normalization)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Train the Model](#1-train-the-model)
  - [2. Predict a Price](#2-predict-a-price)
  - [3. Plot the Regression Line (Bonus)](#3-plot-the-regression-line-bonus)
- [Algorithm Details](#algorithm-details)
- [Hyperparameters](#hyperparameters)
- [Example Output](#example-output)
- [Bonus Features](#bonus-features)
- [Limitations](#limitations)
- [License](#license)

---

# Overview

The dataset contains two values for each car:

- **Mileage (km)**
- **Price (€)**

The goal is to train a model capable of estimating the price of a car using its mileage.

Since car prices generally decrease as mileage increases, we expect the relationship to be approximately linear and negative.

---

# How Linear Regression Works

Linear regression attempts to fit a straight line through the dataset.

The model learns two parameters:

- **θ₀ (theta0)** → intercept
- **θ₁ (theta1)** → slope

The prediction formula is:

```text
estimatePrice(mileage) = θ₀ + θ₁ × mileage
```

Where:

- `θ₀` represents the estimated price when mileage is `0`
- `θ₁` represents how much the price changes for each additional kilometer

Initially:

```text
θ₀ = 0
θ₁ = 0
```

The training process updates these values using gradient descent.

---

# Hypothesis Function

The hypothesis function predicts the car price from a mileage value:

```text
estimatePrice(mileage) = θ₀ + θ₁ × mileage
```

Example:

```text
estimatePrice(100000) = 8500 + (-0.021 × 100000)
                       = 6400
```

---

# Gradient Descent

Gradient descent is an optimization algorithm used to minimize the prediction error.

At every iteration:

1. Predict prices using current parameters
2. Compute the error
3. Update parameters to reduce the cost

Update rules:

```text
tmpθ₀ = (learningRate / m) × Σ(estimatePrice(mileage[i]) - price[i])

tmpθ₁ = (learningRate / m) × Σ((estimatePrice(mileage[i]) - price[i]) × mileage[i])

θ₀ = θ₀ - tmpθ₀
θ₁ = θ₁ - tmpθ₁
```

Where:

- `m` = number of training examples
- `learningRate` = gradient descent step size
- `estimatePrice - price` = prediction error

The parameters are updated **simultaneously** each iteration.

---

# Feature Normalization

Mileage values are very large compared to prices, which can make gradient descent unstable.

To improve convergence, mileage values are normalized using **Z-score standardization**:

```text
mileage_norm = (mileage - mean_mileage) / std_mileage
```

After training, the parameters are converted back to the original scale:

```text
θ₀_original = θ₀_norm - θ₁_norm × (mean_mileage / std_mileage)

θ₁_original = θ₁_norm / std_mileage
```

This allows predictions to work directly with raw mileage values.

---

# Project Structure

```text
ft_linear_regression/
├── data.csv          # Dataset (km, price)
├── train.py          # Training script
├── predict.py        # Price prediction script
├── plot.py           # Bonus: data visualization
├── thetas.txt        # Saved parameters after training
└── README.md
```

---

# Installation

## Requirements

- Python 3

The mandatory part uses only Python's standard library.

For the bonus visualization:

```bash
pip install matplotlib
```

---

# Usage

## 1. Train the Model

Run the training script:

```bash
python3 train.py
```

The program will:

- Read `data.csv`
- Normalize mileage values
- Train the model using gradient descent
- Save the learned parameters to `thetas.txt`

Example output:

```text
Training completed.
θ₀ = 8499.5996
θ₁ = -0.0214
```

---

## 2. Predict a Price

Run the prediction script:

```bash
python3 predict.py
```

Example:

```text
Enter mileage: 100000
Estimated price: 6359.60 €
```

---

## 3. Plot the Regression Line (Bonus)

Visualize the dataset and regression line:

```bash
python3 plot.py
```

The script displays:

- Original data points
- Learned regression line

---

# Algorithm Details

## Gradient Descent Pseudocode

```text
for iteration in range(iterations):

    sum0 = 0
    sum1 = 0

    for each training example:

        estimate = theta0 + theta1 * mileage_norm
        error = estimate - price

        sum0 += error
        sum1 += error * mileage_norm

    tmp0 = (learning_rate / m) * sum0
    tmp1 = (learning_rate / m) * sum1

    theta0 -= tmp0
    theta1 -= tmp1
```

---

# Hyperparameters

```text
learning_rate = 0.01
iterations = 5000
```

- A smaller learning rate may improve stability
- More iterations may improve convergence
- If the cost diverges, reduce the learning rate

---

# Example Output

## Training

```text
Iteration 0: cost = 18324756.00
Iteration 500: cost = 2389451.23
Iteration 1000: cost = 1432876.54
...
Training completed.

θ₀ = 8499.5996
θ₁ = -0.0214
```

## Prediction

```text
Enter mileage: 200000
Estimated price: 4209.81 €
```

---

# Bonus Features

Possible improvements:

- Cost visualization during training
- Mean Squared Error (MSE) calculation
- R² score calculation
- Animated gradient descent visualization
- Polynomial regression support
- Multiple feature support

---

# Limitations

- The model assumes a linear relationship between mileage and price
- Predictions outside the training range may be inaccurate
- Extreme mileage values may produce unrealistic prices
- Outliers can strongly affect the regression line
- No regularization is implemented

---

# License

This project was created for educational purposes as part of the 42 school curriculum.