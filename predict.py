from utils import load_thetas, predict_price


def main():
    try:
        theta0, theta1 = load_thetas()
    except FileNotFoundError:
        theta0, theta1 = 0.0, 0.0
        print("No trained thetas found — using theta0=0, theta1=0.")

    try:
        mileage = float(input("Enter mileage: "))
        if mileage < 0:
            print("Error: mileage can't be negative.")
            return
        price = max(0, predict_price(mileage, theta0, theta1))
        print(f"Predicted price: {price:.2f}")
    except ValueError:
        print("Invalid input. Please enter a number.")


if __name__ == "__main__":
    main()