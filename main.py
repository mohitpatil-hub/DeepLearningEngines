import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from models import logistic_regression
from models import two_layer_nn
from models import deep_l_layer


def load_data(data_id=1489):
    X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=False)
    X = X.astype(float)
    y = LabelEncoder().fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train.T, y_train.reshape(1, -1), X_test.T, y_test.reshape(1, -1)


def accuracy(y_pred, y_true):
    return float(np.mean(y_pred == y_true) * 100)


def main():
    train_x, train_y, test_x, test_y = load_data(data_id=1489)
    n_x = train_x.shape[0]
    lr = 0.1
    iters = 3000

    t0 = time.perf_counter()
    log_params, log_costs = logistic_regression.logistic_model(
        train_x, train_y, learning_rate=lr, num_iterations=iters
    )
    t_log = time.perf_counter() - t0
    log_train_acc = accuracy(logistic_regression.predict(train_x, log_params), train_y)
    log_test_acc = accuracy(logistic_regression.predict(test_x, log_params), test_y)

    t0 = time.perf_counter()
    two_params, two_costs = two_layer_nn.two_layer_model(
        train_x, train_y, layers_dims=(n_x, 20, 1), learning_rate=lr, num_iterations=iters
    )
    t_two = time.perf_counter() - t0
    two_train_acc = accuracy(two_layer_nn.predict(train_x, two_params), train_y)
    two_test_acc = accuracy(two_layer_nn.predict(test_x, two_params), test_y)

    t0 = time.perf_counter()
    deep_params, deep_costs = deep_l_layer.L_layer_model(
        train_x, train_y, layers_dims=[n_x, 32, 16, 8, 1], learning_rate=lr, num_iterations=iters
    )
    t_deep = time.perf_counter() - t0
    deep_train_acc = accuracy(deep_l_layer.predict(train_x, deep_params), train_y)
    deep_test_acc = accuracy(deep_l_layer.predict(test_x, deep_params), test_y)

    results = [
        ("Logistic Regression", log_train_acc, log_test_acc, log_costs[-1], t_log),
        ("2-Layer NN [20, 1]", two_train_acc, two_test_acc, two_costs[-1], t_two),
        ("Deep L-Layer [32,16,8,1]", deep_train_acc, deep_test_acc, deep_costs[-1], t_deep),
    ]

    print(f"{'Model':<26} | {'Train Acc':>9} | {'Test Acc':>8} | {'Final Cost':>10} | {'Time (s)':>8}")
    print("-" * 73)
    for name, tr, te, c, sec in results:
        print(f"{name:<26} | {tr:>8.2f}% | {te:>7.2f}% | {c:>10.4f} | {sec:>8.2f}")

    steps = np.arange(0, iters, 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(steps, log_costs, label="Logistic Regression", linewidth=2)
    axes[0].plot(steps, two_costs, label="2-Layer NN", linewidth=2)
    axes[0].plot(steps, deep_costs, label="Deep L-Layer NN", linewidth=2)
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cross-Entropy Cost")
    axes[0].set_title("Training Loss Convergence")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    names = [r[0] for r in results]
    test_accs = [r[2] for r in results]
    bars = axes[1].bar(names, test_accs, color=["#6c757d", "#0d6efd", "#198754"])
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Test Accuracy Comparison")
    for bar, acc in zip(bars, test_accs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.1f}%", ha="center")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
