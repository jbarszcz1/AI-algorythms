import numpy as np


def gradient_descent(X0, grX0, f, learning_rate, iter):
    X = np.array(X0) if not isinstance(X0, np.ndarray) else X0

    for i in range(iter):
        grad = grX0(*X) if X.ndim > 0 and len(X) > 1 else grX0(X)
        X = X - learning_rate * grad

        f_val = f(*X) if X.ndim > 0 and len(X) > 1 else f(X)
        print(f"Iteration {i+1}: X = {X}, f = {f_val:.4f}")

    return X


def sgd_momentum(X0, grX0, f, learning_rate=0.01, iterations=1000, momentum=0.9):

    is_1d = np.isscalar(X0) or (isinstance(X0, np.ndarray) and X0.ndim == 0)

    if is_1d:
        X = float(X0)
        velocity = 0.0

        for i in range(iterations):
            grad = grX0(X)
            velocity = momentum * velocity - learning_rate * grad
            X = X + velocity

            if (i+1) % 200 == 0:
                print(f"Iteration {i+1}: X = {X:.6f}, f = {f(X):.6f}")
                print(f"Iteration {i+1}: X = {X:.6f}, f = {f(X):.6f}, velocity = {velocity:.6f}, grad = {grad:.6f}")
    else:
        X = np.array(X0, dtype=float)
        velocity = np.zeros_like(X)

        for i in range(iterations):
            grad = grX0(*X)
            velocity = momentum * velocity - learning_rate * grad
            X = X + velocity

            if (i+1) % 200 == 0:
                print(f"Iteration {i+1}: X = {X}, f = {f(*X):.6f}")

    return X
