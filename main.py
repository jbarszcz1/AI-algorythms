import numpy as np
import matplotlib.pyplot as plt
from ga_solver import GASolver


def initialize_population(mi, control_length=400):
    P = [np.random.randint(0, 2, size=control_length) for _ in range(mi)]
    return P


def calc_path(control: np.ndarray, time: int = 200, dt: float = 0.1):
    pathx = []
    pathz = []
    posx = np.zeros(control.shape[:-1])
    posz = np.zeros(control.shape[:-1])
    velx = np.zeros(control.shape[:-1])
    velz = np.zeros(control.shape[:-1])
    control = control.reshape(*control.shape[:-1], time, 2)
    t = 0
    pathx.append(posx)
    pathz.append(posz)
    while (posz >= 0).any():
        if t < time:
            cx = control[..., t, 0]
            cz = control[..., t, 1]
        else:
            cx = 0
            cz = 0
        velx = velx + (cx * 15 - 0.5 * velx) * dt
        velz = velz + (cz * 15 - 9.8 - 0.5 * velz) * dt
        velx = velx * (posz >= 0)
        velz = velz * (posz >= 0)
        posx = posx + velx * dt
        posz = posz + velz * dt
        pathx.append(posx)
        pathz.append(posz)
        t += 1
    return pathx, pathz


def calc_target(control: np.ndarray):
    pathx, pathz = calc_path(control)
    return -(pathx[-1] - 350) ** 2


def print_results(result):
    print("\n=== FINAL RESULT ===")
    o_best = result['fitness']
    print(f'Best objective value : {o_best:.2e}')
    print("Found at generation:", result['generation'])
    distance_error = np.sqrt(-result['fitness'])
    print(f"Distance error: {distance_error:.2e} m")


def calc_path_single(x_best):
    control_batch = x_best.reshape(1, -1)
    pathx, pathz = calc_path(control_batch)
    pathx_single = [px[0] for px in pathx]
    pathz_single = [pz[0] for pz in pathz]
    return (pathx_single, pathz_single)


def make_plot_zx(x_best):
    pathx, pathz = calc_path_single(x_best)
    plt.figure(figsize=(10, 7))
    plt.plot(pathx, pathz, label="Trajektoria lotu", linewidth=2)
    plt.title("Symulacja toru lotu obiektu")
    plt.xlabel("Pozycja X (m)")
    plt.ylabel("Pozycja Z (m)")
    plt.grid(True)
    plt.legend()
    plt.show()


def make_plot_xt(x_best):
    pathx, pathz = calc_path_single(x_best)
    time = [i * 0.1 for i in range(len(pathx))]
    plt.figure(figsize=(10, 7))
    plt.plot(time, pathx, label="Wykres x(t)", linewidth=2)
    plt.title("Wykres pozycji w poziomie od czasu")
    plt.ylabel("Pozycja X (m)")
    plt.xlabel("Czas (s)")
    plt.grid(True)
    plt.legend()
    plt.show()


def test_zeros():
    x = np.zeros(400)
    pathx, pathz = calc_path_single(x)
    targ = calc_target(x)
    d = np.sqrt(-targ)
    print(targ, d)
    print(pathx, pathz)
    make_plot_zx(x)
    make_plot_xt(x)


def test_ones():
    x = np.ones(400)
    pathx, pathz = calc_path_single(x)
    targ = calc_target(x)
    d = np.sqrt(-targ)
    print(targ, d)
    print(pathx, pathz)
    make_plot_zx(x)
    make_plot_xt(x)


def test_half_ones():
    x = np.concatenate([np.ones(200), np.zeros(200)])
    pathx, pathz = calc_path_single(x)
    targ = calc_target(x)
    d = np.sqrt(-targ)
    print(targ, d)
    print(pathx, pathz)
    make_plot_zx(x)
    make_plot_xt(x)


def test_random():
    for _ in range(25):
        x = np.random.randint(0, 2, size=400)
        pathx, pathz = calc_path_single(x)
        targ = calc_target(x)
        d = np.sqrt(-targ)
        print(targ, d)


def main():
    solver = GASolver(
        mi=50,
        pm=0.1,
        pc=1,
        tmax=1000,
    )

    print("Solver parameters:", solver.get_parameters())
    P = initialize_population(solver.get_parameters()['mi'])

    result = solver.solve(calc_target, P)

    print_results(result)
    make_plot_zx(result['solution'])
    make_plot_xt(result['solution'])


if __name__ == "__main__":
    main()
