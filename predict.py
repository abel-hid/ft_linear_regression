def load_thetas(filename="thetas.txt"):
    with open(filename, 'r') as f:
        line = f.readline().strip()
        theta0, theta1 = map(float, line.split(','))
    return theta0, theta1

def predict_price(mileage, theta0, theta1):
    return theta0 + theta1 * mileage

def main():
    try:
        theta0, theta1 = load_thetas()
    except FileNotFoundError:
        print("Error: thetas.txt not found. Run train.py first.")
        return
    
    try:
        mileage = float(input("Enter mileage: "))
        price = max(0, theta0 + theta1 * mileage)
        print(f"Predicted price: {price:.2f}")
    except ValueError:
        print("Invalid input. Please enter a number.")

if __name__ == "__main__":
    main()