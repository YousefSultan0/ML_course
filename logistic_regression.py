import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

def sigmoid(x):
  return 1 / (1 + np.exp(-x))

def gradient_descent(X, y, learning_rate=0.01, epochs=1000):
    m, n = X.shape
    W = np.zeros(n + 1) # thetas
    X_b = np.c_[np.ones((m, 1)), X] # x0 is set to 1 and concatinated with x

    for epoch in range(epochs):
        y_pred = sigmoid(X_b.dot(W))
        error = y_pred - y
        gradient = (1/m) * X_b.T.dot(error) # .T is transport .dot is dot product
        W -= learning_rate * gradient

        if epoch % 100 == 0:
          loss = -(1/m) * np.sum(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
          print(f"Epoch {epoch}, Loss: {loss}, Gradient: {gradient}")

    return W

if __name__ == "__main__":
    # Sample data
    iris_ds = load_iris()
    X = iris_ds.data[iris_ds.target != 2]
    y = iris_ds.target[iris_ds.target != 2]


    # Train model
    weights = gradient_descent(X, y, learning_rate=0.01, epochs=1000)

    print("Weights", weights)

    X_plot = X[:, 0]
    plt.scatter(X_plot, y)
    X_plot = X[:, 1]
    plt.scatter(X_plot, y)
    X_plot = X[:, 2]
    plt.scatter(X_plot, y)
    X_plot = X[:, 3]
    plt.scatter(X_plot, y)
