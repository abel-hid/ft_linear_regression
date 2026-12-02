# train.py explained with the real data

This document follows [train.py](train.py) from top to bottom and shows, at each step, the **real values** computed from [data.csv](data.csv). Every number below was produced by running the code on the dataset.

---

## 0. The big picture

The goal is to find two numbers, θ0 and θ1, such that the line

```text
estimatePrice(mileage) = θ0 + θ1 * mileage
```

passes as close as possible to the 24 cars in `data.csv`.

`train.py` does it in five steps:

| Step | Function | What happens |
|---|---|---|
| 1 | `load_data` | read the 24 (mileage, price) pairs from the CSV |
| 2 | `normalize` | rescale mileage so it is around 0 with a spread of 1 |
| 3 | `gradient_descent` | start at θ0 = θ1 = 0 and improve them 5000 times |
| 4 | rescale (in `main`) | convert θ back so they work with real kilometers |
| 5 | `save_thetas` | write θ0, θ1 to `thetas.txt` for `predict.py` |

---

## 1. `load_data`: reading the CSV

```python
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
    if len(mileage) < 2:
        raise ValueError("need at least 2 data rows")
    return np.array(mileage), np.array(price)
```

Line by line:

- `with open(filename, 'r') as f` opens the file and closes it automatically at the end of the block.
- `csv.reader(f)` splits every line on commas: `"240000,3650"` becomes `["240000", "3650"]`.
- `next(reader, None)` reads and throws away the first line, the header `km,price`. It isn't data.
- `if row:` skips empty lines (for example a blank line at the end of the file).
- `float(row[0])` converts the text `"240000"` into the number `240000.0`. If a cell isn't a number, `float` raises `ValueError` and `main` prints a clean error.
- `len(mileage) < 2`: one point is not enough to define a line, so training stops.
- `np.array(...)` converts the Python lists into numpy arrays, so later we can do math on all 24 values at once.

**Result on the real data:**

```text
m = 24 cars
mileage = [240000, 139800, 150500, 185530, 176000, ..., 22899, 61789]
price   = [  3650,   3800,   4400,   4450,   5250, ...,  7990,  8290]
```

- Mileage goes from **22 899 km** to **240 000 km**.
- Prices go from **3 650** to **8 290**, with an average of **6 331.83**.

---

## 2. `normalize`: why and how

```python
def normalize(x):
    mean = np.mean(x)
    std = np.std(x)  # population std: divides by m
    if std == 0:
        raise ValueError("all mileages are identical, cannot fit a line")
    x_norm = (x - mean) / std
    return x_norm, mean, std
```

### 2.1 The problem it solves

Mileages are around 100 000, prices around 6 000. In gradient descent, the step for θ1 is multiplied by the mileage, so it is about 100 000 times bigger than the step for θ0.

This is what happens if you train on **raw** mileage with `learning_rate = 0.01`:

| Iteration | θ0 | θ1 |
|---|---|---|
| 1 | 63.3 | 5 829 025 |
| 2 | −5 891 177 110 | −750 391 143 193 360 |
| 3 | 7.6 × 10¹⁷ | 9.7 × 10²² |

θ1 should be about −0.02, but after one step it is already 5.8 million. Every step overshoots more, and after a few iterations the numbers become infinite. To avoid that with raw data, you'd need a tiny learning rate (around 10⁻¹⁰), and then θ0 would barely move and training would take millions of iterations.

### 2.2 How it works

**Mean** (`np.mean`): the sum divided by m.

```text
sum of mileages = 2 425 590
mean = 2 425 590 / 24 = 101 066.25 km
```

**Standard deviation** (`np.std`): how far, on average, the values are from the mean.

```text
variance = (1/m) * Σ (mileage[i] − mean)²  = 2 658 968 810.52
std      = √variance                         = 51 565.19 km
```

`np.std` divides by **m** by default (population standard deviation). That's the same as the manual formula.

**Normalized value**: `x_norm = (x − mean) / std`. It answers the question "how many standard deviations is this car away from the average mileage?"

Real examples:

| Car | Mileage | Calculation | x_norm |
|---|---|---|---|
| 0 | 240 000 | (240 000 − 101 066.25) / 51 565.19 | **+2.694** (very high mileage) |
| 13 | 97 500 | (97 500 − 101 066.25) / 51 565.19 | **−0.069** (almost average) |
| 22 | 22 899 | (22 899 − 101 066.25) / 51 565.19 | **−1.516** (low mileage) |

After normalization:
- the mean of `x_norm` is **0** (computed: 2.6 × 10⁻¹⁶, which is 0 up to rounding),
- the mean of `x_norm²` is **1**.

All values are now between −1.52 and +2.69, the same order of size as 1, so θ0 and θ1 can learn at similar speeds.

**`std == 0`**: if every car had the same mileage, we would divide by zero. In that case you can't fit a slope anyway, so the program stops with an error message.

**Why also return `mean` and `std`?** They are needed in step 4 to convert θ back to real kilometers.

> Normalization changes only the **input** given to the algorithm. The hypothesis and the update formulas are exactly the ones in the subject.

---

## 3. `gradient_descent`: the learning

```python
def gradient_descent(mileage, price, theta0, theta1, learning_rate, iterations):
    m = len(mileage)
    for _ in range(iterations):
        estimate = theta0 + theta1 * mileage  # estimatePrice for all m cars at once
        error = estimate - price

        tmp_theta0 = learning_rate * (1 / m) * np.sum(error)
        tmp_theta1 = learning_rate * (1 / m) * np.sum(error * mileage)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    return theta0, theta1
```

It is called from `main` with:

```text
mileage       = x_norm (the normalized mileages)
price         = the 24 real prices
theta0        = 0.0
theta1        = 0.0
learning_rate = 0.01
iterations    = 5000
m             = 24
```

### 3.1 Mapping each line to the subject's formula

The subject's formulas:

```text
tmpθ0 = learningRate * (1/m) * Σ (estimatePrice(mileage[i]) − price[i])
tmpθ1 = learningRate * (1/m) * Σ (estimatePrice(mileage[i]) − price[i]) * mileage[i]
```

| Code | Subject |
|---|---|
| `estimate = theta0 + theta1 * mileage` | `estimatePrice(mileage[i])` for every i |
| `error = estimate - price` | `estimatePrice(mileage[i]) − price[i]` |
| `np.sum(error)` | `Σ (estimatePrice − price)` |
| `np.sum(error * mileage)` | `Σ (estimatePrice − price) * mileage[i]` |
| `learning_rate * (1 / m) * ...` | `learningRate * (1/m) * ...` |

**How the numpy lines work.** `mileage` is an array of 24 numbers.
- `theta1 * mileage` multiplies **each** of the 24 values by θ1.
- `theta0 + ...` adds θ0 to each of them.
- `estimate - price` and `error * mileage` work element by element: element 0 with element 0, element 1 with element 1, and so on.
- `np.sum` adds the 24 results together. It is the Σ.

So one line replaces a `for i in range(m)` loop.

### 3.2 Iteration 1, with real numbers

At the start, θ0 = 0 and θ1 = 0.

**Estimate.** `0 + 0 * mileage` gives 0 for every car: the model predicts that every car is free.

**Error** = estimate − price:

```text
error = [0 − 3650, 0 − 3800, 0 − 4400, ...] = [−3650, −3800, −4400, ..., −8290]
```

Every error is negative, because the model predicts too low for every car.

**Sum for θ0:**

```text
np.sum(error) = −151 964            (minus the sum of all prices)
tmp_theta0    = 0.01 * (1/24) * (−151 964) = −63.3183
```

**Sum for θ1.** Each error is multiplied by that car's normalized mileage. For the first three cars:

```text
car 0: −3650 * 2.694 = −9 834
car 1: −3800 * 0.751 = −2 854
car 2: −4400 * 0.959 = −4 218
...
```

Cars with a **positive** x_norm (high mileage) push this sum down. Cars with a **negative** x_norm (low mileage) push it up, and they are also the expensive ones, so they push harder. In total:

```text
np.sum(error * mileage) = +26 544.48
tmp_theta1              = 0.01 * (1/24) * 26 544.48 = +11.0602
```

**Update:**

```text
theta0 = 0 − (−63.3183) = +63.3183
theta1 = 0 − (+11.0602) = −11.0602
```

Already after one step, the model has "understood" two things:
- prices are positive, so θ0 goes up,
- more kilometers means a lower price, so θ1 goes down.

### 3.3 Why we subtract (`-=`)

`(1/m) * Σ error` and `(1/m) * Σ error * mileage` are the **gradient** of the cost function. The gradient points in the direction where the error **increases**. Subtracting moves in the opposite direction, toward a smaller error.

The comment in the code says the same thing intuitively:
- If the errors are mostly **positive** (we predict too high), `tmp` is positive, and subtracting it lowers θ.
- If they are mostly **negative** (we predict too low, like at iteration 1), `tmp` is negative, and subtracting it raises θ.

### 3.4 The simultaneous update

```python
tmp_theta0 = ...   # computed with the OLD theta0 and theta1
tmp_theta1 = ...   # computed with the OLD theta0 and theta1
theta0 -= tmp_theta0
theta1 -= tmp_theta1
```

Both `tmp` values are computed **before** either θ changes, because `error` was computed once, at the top of the iteration, from the old θ.

The **wrong** version would be:

```python
theta0 -= learning_rate * (1/m) * np.sum(theta0 + theta1 * mileage - price)
theta1 -= learning_rate * (1/m) * np.sum((theta0 + theta1 * mileage - price) * mileage)
#                                          ^^^^^^ already the NEW theta0
```

Here the second line would use the new θ0 together with the old θ1. That is a mix of two different points, so it is no longer a true gradient step. The evaluation sheet checks exactly this.

### 3.5 How the values evolve

`cost` is the mean squared error divided by 2, `(1/2m) * Σ error²`. It measures how bad the line is.

| After iteration | θ0 (normalized) | θ1 (normalized) | cost |
|---|---|---|---|
| 0 (start) | 0 | 0 | 20 880 519 |
| 1 | 63.32 | −11.06 | 20 469 431 |
| 2 | 126.00 | −22.01 | 20 066 524 |
| 3 | 188.06 | −32.85 | 19 671 634 |
| 10 | 605.44 | −105.76 | 17 118 896 |
| 100 | 4 014.18 | −701.18 | 2 990 534 |
| 500 | 6 290.23 | −1 098.75 | 223 714 |
| 1 000 | 6 331.56 | −1 105.97 | 222 823 |
| 2 000 | 6 331.833322 | −1 106.019879 | 222 822.6225 |
| **5 000** | **6 331.8333333** | **−1 106.0198810** | **222 822.6225** |

What the table shows:
- The cost drops **94 times** (from 20.9 million to 223 000).
- Steps are big at the start, when the error is big, and get smaller and smaller, because the gradient goes to 0 as we approach the minimum.
- After about 1 000 iterations the values hardly change any more, and at 5 000 they are stable to 10 digits.

**Why it converges so well.** On normalized data, each iteration shrinks the remaining distance to the best θ by a factor of (1 − 0.01) = 0.99. After 5 000 iterations: 0.99⁵⁰⁰⁰ ≈ e⁻⁵⁰ ≈ 10⁻²², which is effectively zero.

**A nice check.** The final θ0_norm, **6 331.8333**, is exactly the **average price**. That is not a coincidence: the mean of x_norm is 0, so at the average mileage (x_norm = 0) the best line passes through the average price.

### 3.6 The effect of the learning rate (same data, 50 iterations)

| learning_rate | θ0 after 50 iterations | Result |
|---|---|---|
| 0.01 | not yet near the target | slow but safe (that's why we use 5000 iterations) |
| 0.1 | 6 299.20 | close to 6 331.83, fast |
| 1.0 | 6 331.83 | finished almost immediately |
| 2.1 | −736 967 | **diverges**: each step overshoots and the error explodes |

On normalized data, any value below 2 converges. 0.01 with 5000 iterations is a safe choice.

---

## 4. Converting back to real kilometers (in `main`)

```python
theta0_orig = theta0_norm - theta1_norm * (mean_m / std_m)
theta1_orig = theta1_norm / std_m
```

The model learned to work with **normalized** mileage:

```text
price = θ0n + θ1n * (x − mean) / std
```

But `predict.py` receives **raw** kilometers. Expanding the expression:

```text
price = θ0n + (θ1n / std) * x − θ1n * mean / std
      = (θ0n − θ1n * mean / std)  +  (θ1n / std) * x
         └──────── θ0 ────────┘      └── θ1 ──┘
```

With the real numbers:

```text
θ0 = 6331.8333 − (−1106.0199) * (101066.25 / 51565.19)
   = 6331.8333 + 1106.0199 * 1.95997
   = 6331.8333 + 2167.7663
   = 8499.5996

θ1 = −1106.0199 / 51565.19 = −0.0214489636
```

**What these numbers mean:**
- **θ0 = 8 499.60**: the predicted price of a car with 0 km.
- **θ1 = −0.02145**: every extra kilometer lowers the price by about 0.02, so every 10 000 km cost about 214.

**Check against the exact solution.** Linear regression also has an exact formula (least squares). It gives θ0 = 8499.599649933216 and θ1 = −0.021448963591702303. Our gradient descent matches it to about 12 digits.

---

## 5. `save_thetas`: writing the result

```python
def save_thetas(theta0, theta1, filename="thetas.txt"):
    with open(filename, 'w') as f:
        f.write(f"{theta0:.10f},{theta1:.10f}")
```

- `'w'` creates the file, or overwrites it if it already exists.
- `:.10f` writes the number with 10 decimals. That matters for θ1: written as `-0.02`, it would lose precision, and predictions would be off by about 290 at 200 000 km.

Content of `thetas.txt` after training:

```text
8499.5996499331,-0.0214489636
```

`predict.py` reads this line, splits it on the comma, and uses the two numbers.

---

## 6. `main`: putting it together

```python
def main():
    try:
        mileage, price = load_data("data.csv")
        mileage_norm, mean_m, std_m = normalize(mileage)
    except FileNotFoundError:
        sys.exit("Error: data.csv not found.")
    except (ValueError, IndexError) as e:
        sys.exit(f"Error: invalid data.csv ({e}).")
```

- **`FileNotFoundError`**: `data.csv` does not exist.
- **`ValueError`**: a cell isn't a number, there are fewer than 2 rows, or all mileages are identical.
- **`IndexError`**: a row has only one column, so `row[1]` doesn't exist.
- **`sys.exit("message")`** prints the message and stops the program with exit code 1, instead of a traceback. The evaluation counts an uncontrolled crash as a fail.

```python
    learning_rate = 0.01
    iterations = 5000
    theta0 = 0.0
    theta1 = 0.0
```

These are the hyperparameters and the starting point. The subject says θ0 and θ1 start at 0.

```python
    theta0_norm, theta1_norm = gradient_descent(mileage_norm, price, theta0, theta1, learning_rate, iterations)
```

Training happens on the **normalized** mileage, but with the **real** prices.

Then come the rescale (section 4) and the save (section 5). Writing the file can fail too (for example if the folder is read-only). That `OSError` is caught and shown as a clean message.

Real output:

```text
theta0_norm: 6331.8333333333, theta1_norm: -1106.0198809926
theta0_orig: 8499.5996499331, theta1_orig: -0.0214489636
Training completed. Thetas saved: theta0 = 8499.5996, theta1 = -0.0214
```

---

## 7. The result on real cars

Prediction = 8499.5996 − 0.0214489636 × mileage:

| Mileage | Real price | Predicted | Difference |
|---|---|---|---|
| 22 899 | 7 990 | 8 008.44 | +18 |
| 61 789 | 8 290 | 7 174.29 | −1 116 |
| 139 800 | 3 800 | 5 501.03 | +1 701 |
| 240 000 | 3 650 | 3 351.85 | −298 |
| 100 000 | (not in the data) | 6 354.70 | |

The differences are normal. Price depends on more than mileage (model, year, condition…), and a straight line can't capture that. Over the whole dataset, the line explains **73.3 %** of the price variation (R² = 0.733, from `precision.py`).

**Overfitting.** A model that reproduced every CSV price exactly would be memorizing the data, including its noise, and would predict new cars badly. A line has only 2 parameters for 24 points, so it can't overfit here.

**Limitation.** The line reaches price 0 at **396 271 km** and goes negative after that. A linear model doesn't know that a price can't be negative, and predictions far outside the training range (22 899 to 240 000 km) are unreliable.

---

## 8. Defense cheat sheet

| Question | Short answer |
|---|---|
| What is m? | The number of cars in the dataset: 24. |
| Why normalize? | Raw mileage makes the θ1 step about 100 000× bigger than the θ0 step, so training diverges (θ1 = 5.8 million after one step). |
| Is normalization against the subject? | No. The formulas are identical; only the input scale changes, and θ is converted back afterward. |
| Where is the simultaneous update? | `error` is computed once from the old θ; both `tmp` values come from it; θ changes only after. |
| Why `-=`? | The gradient points toward more error, so we go the other way. |
| Why 5000 iterations? | Each step shrinks the distance by 0.99; 0.99⁵⁰⁰⁰ ≈ 10⁻²². The values stop changing after about 2000. |
| Does numpy do the regression? | No. Only `mean`, `std`, `sum` (arithmetic). The hypothesis, the gradients and the loop are written by hand. No `polyfit`. |
| How do you know the result is right? | It matches the exact least-squares solution to about 12 digits. |
| Why does θ0_norm equal the average price? | The mean of x_norm is 0, so at the average mileage the best line goes through the average price. |
