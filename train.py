import numpy as np
from utils import load_data, save_thetas


def normalize(x):
    x = np.array(x)
    mean = x.mean()
    std = x.std()
    x_norm = (x - mean) / std
    return x_norm, mean, std


def gradient_descent(mileage, price, theta0, theta1, learning_rate, iterations):
    m = len(mileage)
    for _ in range(iterations):
        sum_error0 = 0
        sum_error1 = 0
        for i in range(m):
            estimate = theta0 + theta1 * mileage[i]
            error = estimate - price[i]
            sum_error0 += error
            sum_error1 += error * mileage[i]

        tmp_theta0 = (learning_rate / m) * sum_error0
        tmp_theta1 = (learning_rate / m) * sum_error1
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1
    return theta0, theta1


def main():
    mileage, price = load_data("data.csv")
    mileage_norm, mean_m, std_m = normalize(mileage)

    learning_rate = 0.01
    iterations = 1000

    theta0 = 0.0
    theta1 = 0.0

    theta0_norm, theta1_norm = gradient_descent(mileage_norm, price, theta0, theta1, learning_rate, iterations)
    print(f"theta0_norm: {theta0_norm}, theta1_norm: {theta1_norm}")
    theta0_orig = theta0_norm - theta1_norm * (mean_m / std_m)
    theta1_orig = theta1_norm / std_m
    print(f"theta0_orig: {theta0_orig}, theta1_orig: {theta1_orig}")

    save_thetas(theta0_orig, theta1_orig)
    print(f"Training completed. Thetas saved: θ₀ = {theta0_orig:.4f}, θ₁ = {theta1_orig:.4f}")


if __name__ == "__main__":
    main()