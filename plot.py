import sys
import matplotlib.pyplot as plt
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

    x_line = [min(mileage), max(mileage)]
    y_line = [estimate_price(x, theta0, theta1) for x in x_line]

    plt.scatter(mileage, price, color='blue', label='Data points')
    plt.plot(x_line, y_line, color='red', label='Linear regression')
    plt.xlabel('Mileage (km)')
    plt.ylabel('Price')
    plt.title('Car Price Prediction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()
