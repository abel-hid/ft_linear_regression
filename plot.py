import csv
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
    with open(filename, 'r') as f:
        line = f.readline().strip()
        theta0, theta1 = map(float, line.split(','))
    return theta0, theta1

def main():
    # Load data and trained parameters
    mileage, price = load_data("data.csv")
    theta0, theta1 = load_thetas("thetas.txt")
    
    # Create points for the regression line (from min to max mileage)
    x_line = [min(mileage), max(mileage)]
    y_line = [theta0 + theta1 * x for x in x_line]
    print("x_line:", x_line)
    print("y_line:", y_line)
    
    # Plot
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