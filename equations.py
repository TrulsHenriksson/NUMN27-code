from typing import Literal, overload
from abc import ABCMeta, abstractmethod
from ODEplotter.utils.types import Time, Vector, TimeArray, VectorArray, is_time

import numpy as np
from scipy.special import ellipj
from scipy.linalg import toeplitz, circulant
from pathlib import Path

from ODEplotter import ODE, DiscreteSolution
from erk import implicit_runge_kutta, exponential_runge_kutta, RK2, RK4


class ERKEquation(metaclass=ABCMeta):
    name: str
    # Linear part of the derivative function.
    M: np.ndarray[tuple[int, int], np.dtype[np.floating]]

    @abstractmethod
    def f(self, t: Time, state: Vector) -> Vector:
        """Nonlinear part of the derivative function."""
        ...

    @overload
    def exact_solution(self, t: Time) -> Vector: ...
    @overload
    def exact_solution(self, t: TimeArray) -> VectorArray: ...
    def exact_solution(self, t: Time | TimeArray) -> Vector | VectorArray:
        raise NotImplementedError("Exact solution not specified")

    @abstractmethod
    def hamiltonian(self, states: VectorArray) -> np.ndarray:
        """Calculate the Hamiltonian at each point, i.e. the energy."""
        ...

    def solve_rk(self, t0: Time, y0: Vector, h: Time, order: Literal[2, 4], debug_level=0):
        return DiscreteSolution(
            implicit_runge_kutta(
                lambda t, y: self.M @ y + self.f(t, y),
                t0,
                y0.copy(),
                h,
                RK2 if order == 2 else RK4,
                debug_level=debug_level,
            )
        )

    def solve_erk(self, t0: Time, y0: Vector, h: Time, order: Literal[2, 4], debug_level=0):
        return DiscreteSolution(
            exponential_runge_kutta(
                self.M,
                self.f,
                t0,
                y0.copy(),
                h,
                RK2 if order == 2 else RK4,
                debug_level=debug_level,
            )
        )

    def save_solution(
        self,
        t_start: Time,
        t_end: Time,
        h: Time,
        method_name: str,
        ts: TimeArray,
        states: VectorArray,
    ):
        filename = f"{t_start}-{t_end},{h}"
        directory = f"solutions/{self.name}/{method_name}"
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Saving to: {directory}/{filename}.npz")
        np.savez(f"{directory}/{filename}", ts=ts, states=states)

    def get_saved_solution(
        self,
        t_start: Time,
        t_end: Time,
        h: Time,
        method_name: str,
        *,
        check_only=False,
    ) -> DiscreteSolution:
        filename = f"{t_start}-{t_end},{h}"
        arrays = np.load(f"solutions/{self.name}/{method_name}/{filename}.npz")
        if not check_only:
            print(f"Using cached: solutions/{self.name}/{method_name}/{filename}.npz")

        ts, states = arrays["ts"], arrays["states"]
        sol = DiscreteSolution(iter([(ts[0], states[0])]))
        sol.ts = ts
        sol.ys = states
        return sol


class Duffing(ERKEquation):
    name = "Duffing"

    def __init__(self, omega: float, k: float):
        self.omega = omega
        self.k = k

        self.M = np.array([[0.0, -omega**2], [1.0, 0.0]])

    def f(self, t: Time, state: Vector) -> Vector:
        p, q = state
        return np.array((self.k**2 * q * (2 * q**2 - 1), 0.0))

    def exact_solution(self, t: Time | TimeArray):
        qs, *_ = ellipj(self.omega * t, (self.k / self.omega)**2)
        if is_time(t):
            return qs
        return qs[:, None]

    def hamiltonian(self, states: VectorArray) -> np.ndarray:
        ps, qs = states.T
        qs_sqr = qs**2
        return 0.5 * (ps**2 + self.omega**2 * qs_sqr + self.k**2 * qs_sqr * (1 - qs_sqr))


class FermiPastaUlamTsingou(ERKEquation):
    name = "Fermi-Pasta-Ulam-Tsingou"

    def __init__(self, omega: float):
        self.omega = omega
        self.m = 3

        self.M = np.zeros((4 * self.m, 4 * self.m))
        self.M[2 * self.m :, : 2 * self.m] = np.eye(2 * self.m)
        self.M[self.m : 2 * self.m, 3 * self.m :] = -(omega**2) * np.eye(self.m)

        y0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1 / omega, 0.0, 0.0])
        h = 1/2000
        try:
            self.RKF_sol = self.get_saved_solution(0.0, 100.0, h, "exact")
        except FileNotFoundError:
            self.RKF_sol = self.solve_erk(0.0, y0, h, order=2)
            print("Solving FPUT more accurately, this may take a while...")
            self.RKF_sol.load_until(100.0)
            self.save_solution(0.0, 100.0, h, "exact", self.RKF_sol.ts_array, self.RKF_sol.ys_array)

    def f(self, t: Time, state: Vector) -> Vector:
        y, x = state[: 2 * self.m], state[2 * self.m :]

        # Terms of the gradient of U
        first_term = (x[0] - x[self.m]) ** 3
        middle_terms = [
            (x[i + 1] - x[self.m + i - 1] - x[i] - x[self.m + i]) ** 3
            for i in range(self.m - 1)
        ]
        last_term = (x[self.m - 1] + x[2 * self.m - 1]) ** 3
        terms = (first_term, *middle_terms, last_term)

        gradient = np.array((
            terms[0] - terms[1],
            terms[1] - terms[2],
            -terms[1] + terms[2] + terms[3],
            -terms[0] - terms[1] - terms[2],
            -terms[2],
            terms[3],
        ))
        return np.concat((
            -gradient,
            np.zeros(2 * self.m),
        ))

    def U(self, xs: VectorArray) -> np.ndarray:
        first_term = (xs[:, 0] - xs[:, self.m]) ** 4
        middle_terms = [
            (xs[:, i + 1] - xs[:, self.m + i - 1] - xs[:, i] - xs[:, self.m + i]) ** 4
            for i in range(self.m - 1)
        ]
        last_term = (xs[:, self.m - 1] + xs[:, 2 * self.m - 1]) ** 4
        return 1 / 4 * (first_term + sum(middle_terms) + last_term)

    def hamiltonian(self, states: VectorArray) -> np.ndarray:
        ys = states[:, : 2 * self.m]
        xs = states[:, 2 * self.m :]
        return (
            0.5 * (ys**2).sum(axis=1)
            + self.omega**2 / 2 * (xs[:, self.m :] ** 2).sum(axis=1)
            + self.U(xs)
        )

    def mass_coordinates(self, state: Vector) -> Vector:
        xs = state[2 * self.m:] * 2**0.5
        qs = np.arange(len(xs), dtype=np.float64)
        qs[::2] += (xs[:self.m] + xs[self.m:]) * 0.5
        qs[1::2] += (xs[:self.m] - xs[self.m:]) * 0.5
        return np.concat(([-1.0], qs, [2 * self.m]))

    def updater_resetter_factory(self, ax, sol: DiscreteSolution, label: str):
        xs = self.mass_coordinates(np.zeros(4 * self.m))
        ys = np.zeros_like(xs)
        line, = ax.plot(xs, ys, "s-", ms=6, lw=1, label=label)
        def updater(ts: TimeArray, states: VectorArray):
            if len(ts) < 1:
                return ()
            line.set_xdata(self.mass_coordinates(states[-1]))
            return (line,)
        def resetter(t: Time):
            line.set_xdata(self.mass_coordinates(sol(t)))
            return (line,)
        return updater, resetter

    def exact_solution(self, t):
        result = self.RKF_sol(t)
        # print(len(self.RKF_sol.ts))
        return result


# def spectral_2nd_derivative_matrix(N: int, dx: float):
#     column = np.zeros(N)
#     js = np.arange(1, N // 2 + 1)
#     column[1 : N // 2 + 1] = (-1) ** (js + 1) / js**2
#     # Mirror halfway, excluding the first element
#     column[(N + 1) // 2 :] = column[1 : N // 2 + 1][::-1]
#     column[0] = -column.sum()  # Approximately equal to -np.pi**2 / 6
#     column *= 2 / dx**2
#     return toeplitz(column)

# def vecdot(a, b):
#     """Vectorized dot product. Should have `a.shape == (N, k)` and `b.shape == (N, k)`."""
#     return (a * b).sum(axis=1)

# def vecmatmul(A, v):
#     """Vectorized matrix multiplication. Should have `A.shape == (k, k)` and `v.shape == (N, k)`."""
#     return (A @ v.T).T


# class SineGordon(ERKEquation):
#     name = "Sine-Gordon"

#     def __init__(self, N: int, dx: float):
#         self.N = N
#         self.dx = 10 / self.N

#         self.M = np.zeros((2 * self.N, 2 * self.N))
#         self.M_upper_right = spectral_2nd_derivative_matrix(self.N, dx)
#         self.M[:self.N, self.N:] = self.M_upper_right
#         self.M[self.N:, :self.N] = np.eye(self.N)

#     def f(self, t: Time, state: Vector) -> Vector:
#         u = state[self.N:]
#         return np.concat((-np.sin(u), np.zeros_like(u)))

#     def hamiltonian(self, states: VectorArray) -> np.ndarray:
#         u_prime, u = states[:, :self.N], states[:, self.N:]
#         return (
#             0.5 * vecdot(u_prime, u_prime)
#             + 0.5 * vecdot(u, vecmatmul(-self.M_upper_right, u))
#             - np.cos(u).sum(axis=1)
#         )

# class KleinGordon(ERKEquation):
#     name = "Klein-Gordon"

#     def __init__(self, N: int, dx: float, L: float):
#         self.N = N
#         self.L = L

#         self.M = np.zeros((2 * self.N, 2 * self.N))
#         self.M_upper_right = spectral_2nd_derivative_matrix(self.N, dx)
#         self.M[:self.N, self.N:] = self.M_upper_right
#         self.M[self.N:, :self.N] = np.eye(self.N)

#     def f(self, t: Time, state: Vector) -> Vector:
#         u = state[self.N:]
#         return np.concat((-u - u**3, np.zeros_like(u)))

#     def hamiltonian(self, states: VectorArray) -> np.ndarray:
#         u_prime, u = states[:, :self.N], states[:, self.N:]
#         return (
#             0.5 * vecdot(u_prime, u_prime)
#             + 0.5 * vecdot(u, vecmatmul(-self.M_upper_right, u))
#             + 0.5 * (u_sq := vecdot(u, u))
#             + 0.25 * u_sq**2
#         )
