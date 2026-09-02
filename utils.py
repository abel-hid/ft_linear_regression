import csv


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


def save_thetas(theta0, theta1, filename="thetas.txt"):
    with open(filename, 'w') as f:
        f.write(f"{theta0:.10f},{theta1:.10f}")


def predict_price(mileage, theta0, theta1):
    return theta0 + theta1 * mileage