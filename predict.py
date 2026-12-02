
import math

def load_thetas(filename="thetas.txt"):
    try:
        with open(filename, 'r') as f:
            line = f.readline()
            theta0, theta1 = map(float, line.split(','))
    except FileNotFoundError:
        return 0.0, 0.0
    except ValueError:
        print("Warning: thetas.txt is corrupted, using theta0 = theta1 = 0.")
        return 0.0, 0.0
    return theta0, theta1


def estimate_price(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)


def main():
    theta0, theta1 = load_thetas()

    try:
        mileage = float(input("Enter mileage: "))
    except ValueError:
        print("Invalid input. Please enter a number.")
        return
    except (EOFError, KeyboardInterrupt):
        print()
        return

    if not math.isfinite(mileage) or mileage < 0:
        print("Invalid input. Mileage must be a positive number.")
        return

    price = estimate_price(mileage, theta0, theta1)
    print(f"Estimated price: {price:.2f}")


if __name__ == "__main__":
    main()
