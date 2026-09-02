import matplotlib.pyplot as plt
from utils import load_data, load_thetas


def main():
    try:
        mileage, price = load_data("data.csv")
        theta0, theta1 = load_thetas("thetas.txt")
    except FileNotFoundError as e:
        print(f"Error: {e.filename} not found. Please ensure the file exists.")
        return

    x_line = [min(mileage), max(mileage)]
    y_line = [theta0 + theta1 * x for x in x_line]
    print("x_line:", x_line)
    print("y_line:", y_line)

    plt.scatter(mileage, price, color='blue', label='Data points')
    plt.plot(x_line, y_line, color='red', label='Linear regression')
    plt.xlabel('Mileage (km)')
    plt.ylabel('Price (€)')
    plt.title('Car Price Prediction')
    plt.legend()
    plt.savefig('regression_plot.png')
    print("Saved regression_plot.png")
    plt.show()


if __name__ == "__main__":
    main()