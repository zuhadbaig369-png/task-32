import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("xydataset.csv", header=None)
x = data[1]
y = data[2]
m = 0
b = 0
lr = 0.0001

for i in range(1000):
    y_pred = m * x + b
    dm = (-2 / len(x)) * sum(x * (y - y_pred))
    db = (-2 / len(x)) * sum(y - y_pred)
    m = m - lr * dm
    b = b - lr * db

plt.scatter(x, y, color='blue')
plt.plot(x, m*x + b, color='red')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression using Gradient Descent")
plt.show()