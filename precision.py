import sys
import numpy as np
from train import load_data
from predict import load_thetas, estimate_price


def main():
    try:
        mileage, price = load_data("data.csv")
    except FileNotFoundError:
        sys.exit("Error: data.csv not found.")
    except (ValueError, IndexError) as e:
        sys.exit(f"Error: invalid data.csv ({e}).")
    theta0, theta1 = load_thetas()

    mileage = np.array(mileage)
    price = np.array(price)

    predictions = estimate_price(mileage, theta0, theta1)
    errors = predictions - price

    mae = np.mean(np.abs(errors))                         # mean absolute error
    mse = np.mean(errors ** 2)                            # mean squared error
    rmse = np.sqrt(mse)                                   # root mean squared error
    ss_res = np.sum(errors ** 2)                          # residual sum of squares
    ss_tot = np.sum((price - np.mean(price)) ** 2)        # total sum of squares
    if ss_tot == 0:
        sys.exit("Error: all prices are identical, R2 is undefined.")
    r2 = 1 - ss_res / ss_tot                              # coefficient of determination

    print(f"theta0 = {theta0:.4f}, theta1 = {theta1:.6f}")
    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}  ({r2 * 100:.2f}% of the variance explained by the model)")


if __name__ == "__main__":
    main()
