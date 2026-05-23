# Linear Regression

Linear regression is a statistical and machine learning method used to model the relationship between variables. It tries to find the **best-fit straight line** through data points.

## Formula

\[
y = mx + b
\]

Where:

- **\( y \)** = predicted value (output)
- **\( x \)** = input variable
- **\( m \)** = slope of the line (how much \( y \) changes when \( x \) changes)
- **\( b \)** = intercept (value of \( y \) when \( x = 0 \))

---

## Example

Suppose you want to predict house prices based on house size.

| Size (sq ft) | Price ($k) |
|---|---|
| 1000 | 200 |
| 1500 | 300 |
| 2000 | 400 |

Linear regression finds a line that best matches the trend, such as:

\[
\text{Price} = 0.2 \times \text{Size} + 0
\]

So a 2500 sq ft house would be predicted to cost about \$500k.

---

## What It Is Used For

- Predicting values (prices, sales, temperatures)
- Understanding relationships between variables
- Trend analysis
- Machine learning basics

---

## Types of Linear Regression

### 1. Simple Linear Regression

Uses one input variable:

\[
y = mx + b
\]

### 2. Multiple Linear Regression

Uses several input variables:

\[
y = b_0 + b_1x_1 + b_2x_2 + \cdots + b_nx_n
\]

---

## Visual Explanation

If you plotted data points on a graph, linear regression draws the line that minimizes the overall prediction error.

The goal is to find the line that best represents the relationship between the input data and the predicted output.
