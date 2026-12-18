from ODEplotter.utils.types import Time, Vector

import time
import numpy as np
from matplotlib import pyplot as plt

from ODEplotter import SolutionAnimator, DiscreteSolution
from equations import *
from debug_table import debug_table_header, debug_table_row

plt.rc("savefig", dpi=300)
plt.rc("mathtext", fontset="cm")

FIGURE_DIR = "figures/"


def inspect_solutions(
    eq: ERKEquation,
    t_start: Time,
    t_end: Time,
    h: Time,
    sols: dict[str, DiscreteSolution],
    *,
    ycoord: int = 1,
    ylabel="$y$",
    save=False,
):
    fig, ax = plt.subplots()
    ax.set(
        title=f"Solutions to the {eq.name} equation with $h = {h}$",
        xlabel="Time $t$",
        ylabel=ylabel,
    )

    for label, sol in sols.items():
        sol.plot(t_start, t_end, xcoord=-1, ycoord=ycoord, ax=ax, label=label)

    ts = np.linspace(t_start, t_end, 1000)
    try:
        ax.plot(ts, eq.exact_solution(ts), "--k", label="Exact solution")
    except NotImplementedError:
        # Skip equations with undefined exact solutions
        pass

    ax.legend()
    if save:
        fig.savefig(FIGURE_DIR + f"{eq.name} solutions.png")
    else:
        plt.show()


def inspect_solutions_3d(
    eq: ERKEquation,
    t_start: Time,
    t_end: Time,
    h: Time,
    sols: dict[str, DiscreteSolution],
    xs: np.ndarray,
    *,
    ycoords: slice = slice(None, None),
    zlabel="$y$",
    save=False,
):
    fig = plt.figure()
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax = fig.add_subplot(projection="3d")
    xmin, xmax = xs.min(), xs.max()
    xr = xmax - xmin
    ax.set(
        xlabel="Time $t$",
        ylabel="$x$",
        zlabel=zlabel,
        ylim=(xmin - xr * 0.1, xmax + xr * 0.1),
    )
    ax.view_init(azim=-130)

    ts = np.arange(t_start, t_end, h)
    X, Y = np.meshgrid(ts, xs, indexing="ij")
    for i, (label, sol) in enumerate(sols.items()):
        ax.plot_wireframe(
            X,
            Y,
            sol(ts, load=False)[:, ycoords],
            label=label,
            color=f"C{i}",
            rcount=0,
        )

    ax.legend()
    if save:
        fig.savefig(FIGURE_DIR + f"{eq.name} 3D solutions.png")
    else:
        plt.show()


def animate_solution(
    eq: ERKEquation,
    t_start: Time,
    t_end: Time,
    h: Time,
    sols: dict[str, DiscreteSolution],
    xs: np.ndarray,
    *,
    ycoords: slice = slice(None, None),
    speed: float = 5.0,
    save=False,
    custom_updater_resetter_factory=None,
    filename_extra="",
    **line_kwargs,
):
    states = next(iter(sols.values())).get_arrays_between([t_start, t_end])[1][0][:, ycoords]
    ymax, ymin = states.max(), states.min()

    fig, ax = plt.subplots()
    ax.set(
        title=f"Solutions to the {eq.name} equation with $h = {h}$",
        xlabel="$x$",
        ylabel="$y(t)$",
        ylim=(ymin, ymax)
    )

    animator = SolutionAnimator()

    def updater_resetter_factory(sol, label):
        line, = ax.plot(xs, sol(t_start)[ycoords], **line_kwargs, label=label)
        def updater(ts: TimeArray, states: VectorArray):
            if len(ts) < 1:
                return ()
            line.set_ydata(states[-1, ycoords])
            return line,
        def resetter(t: Time):
            line.set_ydata(sol(t)[ycoords])
            return line,
        return updater, resetter

    for label, sol in sols.items():
        if custom_updater_resetter_factory is None:
            animator.animate(sol, *updater_resetter_factory(sol, label))
        else:
            animator.animate(sol, *custom_updater_resetter_factory(ax, sol, label))

    animator.animate_time_text(ax)
    ax.legend(loc="upper right")
    animator.render(
        fig,
        t_start,
        t_end,
        filename=f"{FIGURE_DIR}{eq.name} animation{filename_extra}.mp4" if save else None,
        speed=speed,
    )
    if not save:
        plt.show()


def inspect_errors(
    eq: ERKEquation,
    t_start: Time,
    t_end: Time,
    h: Time,
    sols: dict[str, DiscreteSolution],
    *,
    ycoord: slice = slice(None),
    save=False,
):
    fig, ax = plt.subplots()
    ax.set(
        title=f"Global errors in the {eq.name} equation with $h={h}$",
        xlabel="Time $t$",
        ylabel="Global error",
        xscale="log",
        yscale="log",
    )

    for label, sol in sols.items():
        (ts,), (ys,) = sol.get_arrays_between([t_start, t_end])
        exact_values = eq.exact_solution(ts)
        ax.plot(ts, abs(ys[:, ycoord] - exact_values).max(axis=1), label=label, lw=1)

    ax.legend()
    if save:
        fig.savefig(FIGURE_DIR + f"{eq.name} global errors.png")
    else:
        plt.show()


def inspect_energy_drift(
    eq: ERKEquation,
    t_start: Time,
    t_end: Time,
    h: Time,
    sols: dict[str, DiscreteSolution],
    *,
    relative=False,
    save=False,
):
    fig, axs = plt.subplots(2, 2, squeeze=False, figsize=(8, 8))
    fig.subplots_adjust(left=0.1, bottom=0.06, right=0.99, top=0.92, wspace=0.25)
    axs = axs.flatten()
    fig.suptitle(f"Energy preservation in the {eq.name} equation with $h={h}$")
    for ax in axs:
        ax.set(
            xlabel="Time $t$",
            ylabel="RGEH" if relative else "GEH",
        )

    for i, ((label, sol), ax) in enumerate(zip(sols.items(), axs)):
        (ts,), (ys,) = sol.get_arrays_between([t_start, t_end])
        initial_energy = eq.hamiltonian(sol.y0[None, :])[0]
        y_values = (initial_energy - eq.hamiltonian(ys)) / (initial_energy if relative else 1.0)
        ax.plot(ts, y_values, label=label, lw=0.2, color=f"C{i}")
        ax.legend(loc="upper right")

    if save:
        fig.savefig(FIGURE_DIR + f"{eq.name} energy preservation.png")
    else:
        plt.show()


def solve(
    eq: ERKEquation,
    t0: float,
    t_end: float,
    y0: Vector,
    h: Time,
    methods=("RK2", "RK4", "ERK2", "ERK4"),
    *,
    use_cached=True,
    debug_level: int = 0,
):
    sols = {
        "RK2": eq.solve_rk(t0, y0, h, order=2, debug_level=debug_level),
        "RK4": eq.solve_rk(t0, y0, h, order=4, debug_level=debug_level),
        "ERK2": eq.solve_erk(t0, y0, h, order=2, debug_level=debug_level),
        "ERK4": eq.solve_erk(t0, y0, h, order=4, debug_level=debug_level),
    }
    sols = {method: sols[method] for method in methods}

    if use_cached:
        for method, sol in sols.items():
            try:
                saved_sol = eq.get_saved_solution(t0, t_end, h, method)
                sols[method] = saved_sol
            except FileNotFoundError:
                pass

    # Warm up the JIT-compiled functions with a dry run
    if any(sol.ts[-1] < t_end for sol in sols.values()):
        eq.solve_rk(t0, y0, h, order=2).load(1)
        eq.solve_erk(t0, y0, h, order=2).load(1)
    # Test speed
    print()
    print(eq.name + " equation:")
    debug_table_header(("Method", "^8"), ("CPU time", "^12"))
    for method, sol in sols.items():
        t = time.time()
        sol.load_until(t_end)
        t = time.time() - t
        debug_table_row((method, "^8"), (t, ">12.2f"))
    print()

    for method, sol in sols.items():
        try:
            eq.get_saved_solution(t0, t_end, h, method, check_only=True)
        except FileNotFoundError:
            eq.save_solution(t0, t_end, h, method, *sol.get_arrays())

    return sols


if __name__ == "__main__":
    import sys
    SAVE = "-s" in sys.argv
    USE_CACHED = "-c" not in sys.argv
    DEBUG_LEVEL = 0
    if "-d" in sys.argv:
        args = iter(sys.argv)
        next(arg for arg in args if arg == "-d")
        DEBUG_LEVEL = int(next(args))

    eq = Duffing(10.0, 0.03)
    t0 = 0.0
    t_end = 100.0
    h = 1 / 40
    sols = solve(
        eq,
        t0,
        t_end,
        y0=np.array([10.0, 0.0]),
        h=h,
        use_cached=USE_CACHED,
        debug_level=DEBUG_LEVEL,
    )
    inspect_solutions(eq, t0, 10.0, h, sols, save=SAVE)
    inspect_errors(eq, t0, t_end, h, sols, save=SAVE, ycoord=slice(1, None))
    inspect_energy_drift(eq, t0, t_end, h, sols, save=SAVE)

    omega = 100.0
    eq = FermiPastaUlamTsingou(omega)
    t0 = 0.0
    t_end = 100.0
    h = 1 / 200
    sols = solve(
        eq,
        t0,
        t_end,
        y0=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1 / omega, 0.0, 0.0]),
        h=h,
        use_cached=USE_CACHED,
        debug_level=DEBUG_LEVEL,
    )
    inspect_errors(eq, t0, t_end, h, sols, ycoord=slice(0, None), save=SAVE)
    animate_solution(eq, t0, t_end, h, sols, np.arange(6, 12), ycoords=slice(6, 12), speed=2.0, save=SAVE, filename_extra=" displacements")
    animate_solution(eq, t0, t_end, h, sols, np.arange(6, 12), custom_updater_resetter_factory=eq.updater_resetter_factory, speed=2.0, save=SAVE, filename_extra=" spring")
    inspect_energy_drift(eq, t0, t_end, h, sols, save=SAVE)
