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

def normalize(x):
    mean = sum(x) / len(x)
    variance = sum((xi - mean) ** 2 for xi in x) / len(x)
    std = variance ** 0.5
    x_norm = [(xi - mean) / std for xi in x]
    return x_norm, mean, std

def gradient_descent(mileage, price, theta0, theta1, learning_rate, iterations):
    print("mileage:", mileage)
    print("price:", price)
    print("theta0:", theta0)
    print("theta1:", theta1)
    print("learning_rate:", learning_rate)
    print("iterations:", iterations)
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
        
        
        # if the error is positive, we need to decrease theta0 and theta1 to reduce the estimate, and if it's negative, we need to increase them.
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1
    
    return theta0, theta1

def save_thetas(theta0, theta1, filename="thetas.txt"):
    with open(filename, 'w') as f:
        f.write(f"{theta0:.10f},{theta1:.10f}")

def main():
    mileage, price = load_data("data.csv")
    
    # Normalise mileage
    mileage_norm, mean_m, std_m = normalize(mileage)
    
    learning_rate = 0.01  
    iterations = 5000
    
    theta0 = 0.0
    theta1 = 0.0
    
    theta0_norm, theta1_norm = gradient_descent(mileage_norm, price,
                                                theta0, theta1,
                                                learning_rate, iterations)
    
    # Rescale to original mileage scale
    print(f"theta0_norm: {theta0_norm}, theta1_norm: {theta1_norm}")
    theta0_orig = theta0_norm - theta1_norm * (mean_m / std_m)
    theta1_orig = theta1_norm / std_m
    print(f"theta0_orig: {theta0_orig}, theta1_orig: {theta1_orig}")
    
    save_thetas(theta0_orig, theta1_orig)
    print(f"Training completed. Thetas saved: θ₀ = {theta0_orig:.4f}, θ₁ = {theta1_orig:.4f}")

if __name__ == "__main__":
    main()