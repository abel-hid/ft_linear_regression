
import csv
import sys
import numpy as np

def load_data(filename):
    mileage = []
    price = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if row:
                mileage.append(float(row[0]))
                price.append(float(row[1]))
    if len(mileage) < 2:
        raise ValueError("need at least 2 data rows")
    return np.array(mileage), np.array(price)

def normalize(x):
    mean = np.mean(x)
    std = np.std(x)
    if std == 0:
        raise ValueError("all mileages are identical, cannot fit a line")
    x_norm = (x - mean) / std
    return x_norm, mean, std

def gradient_descent(mileage, price, theta0, theta1, learning_rate, iterations):
    m = len(mileage)
    for _ in range(iterations):
        estimate = theta0 + theta1 * mileage
        error = estimate - price

        tmp_theta0 = learning_rate * (1 / m) * np.sum(error)
        tmp_theta1 = learning_rate * (1 / m) * np.sum(error * mileage)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1
    
    return theta0, theta1

def save_thetas(theta0, theta1, filename="thetas.txt"):
    with open(filename, 'w') as f:
        f.write(f"{theta0:.10f},{theta1:.10f}")

def main():
    try:
        mileage, price = load_data("data.csv")
        mileage_norm, mean_m, std_m = normalize(mileage)
    except FileNotFoundError:
        sys.exit("Error: data.csv not found.")
    except (ValueError, IndexError) as e:
        sys.exit(f"Error: invalid data.csv ({e}).")
    
    learning_rate = 0.01  
    iterations = 5000
    
    theta0 = 0.0
    theta1 = 0.0
    
    theta0_norm, theta1_norm = gradient_descent(mileage_norm, price,
                                                theta0, theta1,
                                                learning_rate, iterations)
    
    print(f"theta0_norm: {theta0_norm:.10f}, theta1_norm: {theta1_norm:.10f}")
    theta0_orig = theta0_norm - theta1_norm * (mean_m / std_m)
    theta1_orig = theta1_norm / std_m
    print(f"theta0_orig: {theta0_orig:.10f}, theta1_orig: {theta1_orig:.10f}")
    
    try:
        save_thetas(theta0_orig, theta1_orig)
    except OSError as e:
        sys.exit(f"Error: cannot write thetas.txt ({e}).")
    print(f"Training completed. Thetas saved: theta0 = {theta0_orig:.4f}, theta1 = {theta1_orig:.4f}")

if __name__ == "__main__":
    main()