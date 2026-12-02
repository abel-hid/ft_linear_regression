
import csv
import sys
import matplotlib.pyplot as plt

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
    return mileage, price

def load_thetas(filename="thetas.txt"):
    try:
        with open(filename, 'r') as f:
            line = f.readline()
            theta0, theta1 = map(float, line.split(','))
    except (FileNotFoundError, ValueError):
        return 0.0, 0.0
    return theta0, theta1

def main():
    try:
        mileage, price = load_data("data.csv")
    except FileNotFoundError:
        sys.exit("Error: data.csv not found.")
    except (ValueError, IndexError) as e:
        sys.exit(f"Error: invalid data.csv ({e}).")
    if not mileage:
        sys.exit("Error: data.csv has no data.")
    theta0, theta1 = load_thetas("thetas.txt")
    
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
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()