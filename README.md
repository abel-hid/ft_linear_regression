# Linear Regression

Linear regression is a statistical and machine learning method used to model the relationship between variables. It tries to find the best-fit straight line through data points.

## Formula

$$
y = mx + b
$$

Where:

- **y** = predicted value (output)
- **x** = input variable
- **m** = slope of the line (how much y changes when x changes)
- **b** = intercept (value of y when x = 0)

---

## Example

Suppose you want to predict house prices based on house size.

| Size (sq ft) | Price ($k) |
|--------------|------------|
| 1000         | 200        |
| 1500         | 300        |
| 2000         | 400        |

Linear regression finds a line that best matches the trend:

$$
\text{Price} = 0.2 \times \text{Size} + 0
$$

So a 2500 sq ft house would be predicted to cost about $500k.

---

## What it is used for

- Predicting values (prices, sales, temperatures)
- Understanding relationships between variables
- Trend analysis
- Machine learning basics

---

## Types of Linear Regression

### 1. Simple Linear Regression

$$
y = mx + b
$$

### 2. Multiple Linear Regression

$$
y = b_0 + b_1x_1 + b_2x_2 + \cdots + b_nx_n
$$

---

## Visual idea

Linear regression draws the best-fit line that minimizes prediction error across all points.
