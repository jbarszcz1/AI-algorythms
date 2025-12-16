import math
import numpy as np
from solver import gradient_descent, sgd_momentum
import matplotlib.pyplot as plt



def ackley_1d(x):
    a = 20
    b = 0.2
    c = 2 * math.pi
    term1 = -a * math.exp(-b * abs(x))
    term2 = -math.exp(math.cos(c * x))
    return term1 + term2 + a + math.e


def ackley_2d(x, y):
    a = 20
    b = 0.2
    c = 2 * math.pi
    term1 = -a * math.exp(-b * math.sqrt(0.5 * (x**2 + y**2)))
    term2 = -math.exp(0.5 * (math.cos(c * x) + math.cos(c * y)))
    return term1 + term2 + a + math.e


def ackley_1d_derivative(x):
    a = 20
    b = 0.2
    c = 2 * math.pi
    if x > 0:
        sign_x = 1
    elif x < 0:
        sign_x = -1
    else:
        return 0.0
    term1 = a * b * sign_x * math.exp(-b * abs(x))
    term2 = c * math.sin(c * x) * math.exp(math.cos(c * x))
    return term1 + term2


def ackley_2d_gradient(x, y):
    a = 20
    b = 0.2
    c = 2 * math.pi

    r = math.sqrt(0.5 * (x**2 + y**2))
    exp_term1 = math.exp(-b * r)
    cos_x = math.cos(c * x)
    cos_y = math.cos(c * y)
    exp_term2 = math.exp(0.5 * (cos_x + cos_y))
    if r > 0:
        dr_dx = x / (2 * r)
        dr_dy = y / (2 * r)
    else:
        return np.array([0.0, 0.0])

    df_dx_term1 = a * b * exp_term1 * dr_dx
    df_dx_term2 = exp_term2 * 0.5 * c * math.sin(c * x)
    df_dx = df_dx_term1 + df_dx_term2

    df_dy_term1 = a * b * exp_term1 * dr_dy
    df_dy_term2 = exp_term2 * 0.5 * c * math.sin(c * y)
    df_dy = df_dy_term1 + df_dy_term2

    return np.array([df_dx, df_dy])


def test_gradient(x, y):
    h = 0.0001

    df_dx_num = (ackley_2d(x+h, y) - ackley_2d(x-h, y)) / (2*h)
    df_dy_num = (ackley_2d(x, y+h) - ackley_2d(x, y-h)) / (2*h)
    grad_ana = ackley_2d_gradient(x, y)

    print(f"Punkt ({x:.2f}, {y:.2f}):")
    print(f"  Numeryczny:  [{df_dx_num:.6f}, {df_dy_num:.6f}]")
    print(f"  Analityczny: [{grad_ana[0]:.6f}, {grad_ana[1]:.6f}]")
    print(f"  Różnica:     [{abs(df_dx_num-grad_ana[0]):.8f}, {abs(df_dy_num-grad_ana[1]):.8f}]\n")


def plot_ackley_1d_with_path(starting_point, final_point, learning_rate, path_history=None):
    x_range = np.linspace(-5, 5, 1000)
    y_range = [ackley_1d(x) for x in x_range]

    plt.figure(figsize=(12, 6))
    plt.plot(x_range, y_range, 'b-', linewidth=2, label='Funkcja Ackleya 1D')
    plt.plot(starting_point, ackley_1d(starting_point), 'go', markersize=12, label=f'Start: x={starting_point:.4f}')
    plt.plot(final_point, ackley_1d(final_point), 'r*', markersize=15, label=f'Koniec: x={final_point:.4f}')

    if path_history is not None and len(path_history) > 0:
        path_x = np.array(path_history)
        path_y = [ackley_1d(x) for x in path_x]
        plt.plot(path_x, path_y, 'orange', linewidth=1, alpha=0.5, label='Ścieżka optymalizacji')

    plt.xlabel('x', fontsize=12)
    plt.ylabel('f(x)', fontsize=12)
    plt.title(f'Funkcja Ackleya 1D - Gradient Descent (lr={learning_rate})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(f'ackley_1d_lr_{str(learning_rate).replace(".", "")}.png', dpi=300)
    plt.show()





def plot_ackley_2d_with_path(starting_point, final_point, learning_rate, path_history=None):
    x_range = np.linspace(-2, 2, 100)
    y_range = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = ackley_2d(X[i, j], Y[i, j])

    # Wykres konturowy
    plt.figure(figsize=(10, 8))
    contour = plt.contour(X, Y, Z, levels=20, cmap='viridis')
    plt.clabel(contour, inline=True, fontsize=8)
    plt.plot(starting_point[0], starting_point[1], 'go', markersize=12, label='Start')
    plt.plot(final_point[0], final_point[1], 'r*', markersize=15, label='Koniec')

    if path_history is not None and len(path_history) > 0:
        path_arr = np.array(path_history)
        plt.plot(path_arr[:, 0], path_arr[:, 1], 'orange', linewidth=2, alpha=0.7, label='Ścieżka')

    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title(f'Funkcja Ackleya 2D - Kontury (lr={learning_rate})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.colorbar(contour, label='f(x,y)')

    plt.tight_layout()
    plt.savefig(f'ackley_2d_lr_{str(learning_rate).replace(".", "")}.png', dpi=300)
    plt.show()


def main():
    starting_point = 4.5
    learning_rate = 0.005
    iterations = 2000

    # minimum = gradient_descent(starting_point, ackley_1d_derivative, ackley_1d, learning_rate, iterations)
    # print(f"Starting point: {starting_point:.4f}, Starting value: {ackley_1d(starting_point):.4f}")
    # print(f"Final point: {minimum:.4f}, Final value: {ackley_1d(minimum):.4f}")
    # plot_ackley_1d_with_path(starting_point, minimum, learning_rate)

    # minimum = sgd_momentum(starting_point, ackley_1d_derivative, ackley_1d, learning_rate, iterations, momentum=0.9)
    # print(f"Starting point: {starting_point:.4f}, Starting value: {ackley_1d(starting_point):.4f}")
    # print(f"Final point: {minimum:.4f}, Final value: {ackley_1d(minimum):.4f}")
    # plot_ackley_1d_with_path(starting_point, minimum, learning_rate )

    x_start = np.random.rand() * 2
    y_start = np.random.rand() * 2

    learning_rate = 0.005
    iterations = 2000

    # starting_points = np.array([x_start, y_start])
    # x_min, y_min = gradient_descent(starting_points, ackley_2d_gradient, ackley_2d, learning_rate, iterations)
    # print(f"\nStarting point: ({x_start:.4f}, {y_start:.4f}), f = {ackley_2d(x_start, y_start):.6f}")
    # print(f"Final point: ({x_min:.4f}, {y_min:.4f}), f = {ackley_2d(x_min, y_min):.6f}")
    # final_points = (x_min, y_min)
    # plot_ackley_2d_with_path(starting_points, final_points, learning_rate)

    starting_points = np.array([x_start, y_start])
    x_min, y_min = sgd_momentum(starting_points, ackley_2d_gradient, ackley_2d, learning_rate, iterations, momentum=0.5)
    print(f"\nStarting point: ({x_start:.4f}, {y_start:.4f}), f = {ackley_2d(x_start, y_start):.6f}")
    print(f"Final point: ({x_min:.4f}, {y_min:.4f}), f = {ackley_2d(x_min, y_min):.6f}")
    final_points = (x_min, y_min)
    plot_ackley_2d_with_path(starting_points, final_points, learning_rate)




main()
