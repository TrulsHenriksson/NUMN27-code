from typing import Callable, Generator
from ODEplotter.utils.types import (
    Time,
    Vector,
    DerivativeFunction,
    TimeArray,
    VectorArray,
    WeightArray,
    WeightMatrix,
)

import numpy as np
from scipy.linalg import expm
from ODEplotter.utils.norms import jit_max_norm as max_norm
from ODEplotter.utils.weighted_sum import weighted_sum

from debug_table import debug_table_header, debug_table_row, debug_table_indent


RK2: tuple[TimeArray, WeightArray, WeightMatrix] = (
    np.array([0.5]),
    np.array([1.0]),
    np.array([[0.5]]),
)

RK4: tuple[TimeArray, WeightArray, WeightMatrix] = (
    np.array([0.5 - 1 / 6 * 3**0.5,
              0.5 + 1 / 6 * 3**0.5]),
    np.array([0.5, 0.5]),
    np.array([
        [0.25, 0.25 - 1 / 6 * 3**0.5],
        [0.25 + 1 / 6 * 3**0.5, 0.25],
    ]),
)



def get_erk_method(rk_method: tuple[TimeArray, WeightArray, WeightMatrix], hM):
    nodes, weights, matrix = rk_method

    erk_weights = weights[:, None, None] * expm((1 - nodes)[:, None, None] * hM)
    erk_matrix = (
        matrix[:, :, None, None]
        * expm(
            (nodes[:, None] - nodes[None, :])[:, :, None, None] * hM
        )
    )

    return erk_weights, erk_matrix


def fixedpoint(
    f: Callable[[Vector], Vector],
    y0: Vector,
    *,
    rtol: float = 0.0,
    atol: float = 1e-14,
    max_iterations: int = 100,
    raise_if_exceeded: bool = True,
    debug_level: int = 0,
    debug_indent: str = "",
) -> tuple[Vector, int]:
    """Apply `f` to `y0` until convergence."""
    y = y0.copy()
    fy = f(y)
    residual = max_norm(fy - y)
    convergence_tolerance = rtol * residual + atol

    if debug_level >= 1:
        debug_table_header(("Iteration", "^11"), ("Residual", "^14"), indent=debug_indent)
        debug_table_row((0, ">11"), (residual, "<14.8g"), indent=debug_indent)

    i = 0  # So it can't be unbound
    for i in range(max_iterations):
        last_y = y.copy()
        y = fy
        fy = f(y)
        residual = max_norm(last_y - y)

        if debug_level >= 1:
            debug_table_row((i + 1, ">11"), (residual, "<14.8g"), indent=debug_indent)

        if residual < convergence_tolerance:
            # Converged
            break
    else:
        if raise_if_exceeded:
            raise RuntimeError(f"The fixed-point method did not converge in {max_iterations} iterations")

    return fy, i + 1


def implicit_runge_kutta(
    derivative: DerivativeFunction,
    t: Time,
    y: Vector,
    h: Time,
    method_parameters: tuple[TimeArray, WeightArray, WeightMatrix],
    *,
    debug_level: int = 0,
) -> Generator[tuple[Time, Vector]]:
    nodes, weights, matrix = method_parameters
    stages = len(nodes)
    derivatives: VectorArray = np.empty((stages, *y.shape), dtype=y.dtype)
    new_stage_vectors: VectorArray = np.empty((stages, *y.shape), dtype=y.dtype)

    yield t, y.copy()

    if debug_level >= 1:
        debug_table_header(("Time", "^11"), ("Fixed-point iterations", "^22"))
        debug_table_row((t, ">11.6f"), ("", ">22"))
    debug_indent = debug_table_indent(11, 22)

    while True:
        # Stack `stages` copies of `y` along the first axis
        times: TimeArray = t + h * nodes
        stage_vectors_guess: VectorArray = np.repeat(y[None, ...], stages, axis=0)

        def iteration_function(vectors: VectorArray) -> VectorArray:
            for i in range(stages):
                derivatives[i] = derivative(times[i], vectors[i])
            for i in range(stages):
                new_stage_vectors[i] = y + h * weighted_sum(derivatives, matrix[i])
            return new_stage_vectors.copy()

        # Solve for $Y = e \otimes y_0 + h (A \otimes I) g(Y)$.
        stage_vectors, iterations = fixedpoint(
            iteration_function,
            stage_vectors_guess,
            debug_level=debug_level - 1,
            debug_indent=debug_indent,
        )

        t += h
        y += h * sum(
            weight * derivative(time, vec)
            for time, vec, weight in zip(times, stage_vectors, weights)
        )

        if debug_level >= 1:
            debug_table_row((t, ">11.6f"), (iterations, ">22"))

        yield t, y.copy()


def exponential_runge_kutta(
    M: np.ndarray[tuple[int, int], np.dtype[np.floating]],
    f: DerivativeFunction,
    t: Time,
    y: Vector,
    h: Time,
    method_parameters: tuple[TimeArray, WeightArray, WeightMatrix],
    *,
    debug_level: int = 0,
) -> Generator[tuple[Time, Vector]]:
    nodes, weights, matrix = method_parameters
    stages = len(nodes)
    f_derivatives: VectorArray = np.empty((stages, *y.shape), dtype=y.dtype)
    new_stage_vectors: VectorArray = np.empty((stages, *y.shape), dtype=y.dtype)

    hM = h * M
    # Get the $e^{c_i h M}$ matrices
    exp_chM = [expm(node * hM) for node in nodes]
    exp_hM = expm(hM)
    # Get the weight and coefficient matrices
    erk_weights, erk_matrix = get_erk_method((nodes, weights, matrix), hM)

    yield t, y.copy()

    if debug_level >= 1:
        debug_table_header(("Time", "^11"), ("Fixed-point iterations", "^22"))
        debug_table_row((t, ">11.6f"), ("", ">22"))
    debug_indent = debug_table_indent(11, 22)

    while True:
        times: TimeArray = t + h * nodes
        # Stack `stages` copies of `y` along the first axis
        stage_vectors_guess: VectorArray = np.repeat(y[None, ...], stages, axis=0)

        def iteration_function(vectors: VectorArray) -> VectorArray:
            for i in range(stages):
                f_derivatives[i] = f(times[i], vectors[i])
            for i in range(stages):
                new_stage_vectors[i] = exp_chM[i] @ y + h * sum(
                    erk_matrix[i, j] @ f_derivatives[j] for j in range(stages)
                )
            return new_stage_vectors.copy()

        # Solve for $Y = e^{chM} (e \otimes y_0) + h \bar{A} f(Y)$.
        stage_vectors, iterations = fixedpoint(
            iteration_function,
            stage_vectors_guess,
            debug_level=debug_level - 1,
            debug_indent=debug_indent,
        )

        t += h
        y = exp_hM @ y + h * sum(
            erk_weight @ f(time, vec)
            for time, vec, erk_weight in zip(times, stage_vectors, erk_weights)
        )

        if debug_level >= 1:
            debug_table_row((t, ">11.6f"), (iterations, ">22"))

        yield t, y.copy()
