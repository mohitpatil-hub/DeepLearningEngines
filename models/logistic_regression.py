import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def initialize_with_zeros(dim):
    w = np.zeros((dim, 1))
    b = 0.0
    return w, b


def propagate(w, b, X, Y):
    m = X.shape[1]
    A = sigmoid(np.dot(w.T, X) + b)
    A_c = np.clip(A, 1e-15, 1 - 1e-15)
    cost = (-1 / m) * np.sum(Y * np.log(A_c) + (1 - Y) * np.log(1 - A_c))

    dw = (1 / m) * np.dot(X, (A - Y).T)
    db = (1 / m) * np.sum(A - Y)

    grads = {"dw": dw, "db": db}
    return grads, np.squeeze(cost)


def logistic_model(X, Y, learning_rate=0.1, num_iterations=3000, print_cost=False):
    w, b = initialize_with_zeros(X.shape[0])
    costs = []

    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        w = w - learning_rate * grads["dw"]
        b = b - learning_rate * grads["db"]

        if i % 100 == 0:
            costs.append(float(cost))
            if print_cost:
                print(f"Logistic | Iteration {i}: {cost:.6f}")

    parameters = {"w": w, "b": b}
    return parameters, costs


def predict(X, parameters):
    w = parameters["w"]
    b = parameters["b"]
    A = sigmoid(np.dot(w.T, X) + b)
    return (A > 0.5).astype(int)