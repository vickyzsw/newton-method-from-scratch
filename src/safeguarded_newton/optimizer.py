from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Array = np.ndarray
Objective = Callable[[Array], float]
Gradient = Callable[[Array], Array]
Hessian = Callable[[Array], Array]


@dataclass(frozen=True)
class OptimizationResult:
    x: Array
    fun: float
    gradient_norm: float
    iterations: int
    converged: bool
    message: str
    history: tuple[dict[str, float], ...]


def _gradient(f: Objective, x: Array, step: float = 1e-5) -> Array:
    grad = np.empty_like(x, dtype=float)
    for i in range(x.size):
        delta = np.zeros_like(x, dtype=float)
        delta[i] = step
        grad[i] = (f(x + delta) - f(x - delta)) / (2 * step)
    return grad


def _hessian(f: Objective, x: Array, step: float = 1e-4) -> Array:
    n = x.size
    hess = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = step
            ej[j] = step
            hess[i, j] = (
                f(x + ei + ej)
                - f(x + ei - ej)
                - f(x - ei + ej)
                + f(x - ei - ej)
            ) / (4 * step**2)
    return (hess + hess.T) / 2


def _positive_definite(hessian: Array, floor: float) -> tuple[Array, float]:
    smallest = float(np.linalg.eigvalsh(hessian).min())
    shift = max(0.0, floor - smallest)
    return hessian + shift * np.eye(hessian.shape[0]), shift


def minimize(
    f: Objective,
    x0: Array,
    *,
    gradient: Gradient | None = None,
    hessian: Hessian | None = None,
    tolerance: float = 1e-6,
    max_iterations: int = 200,
    armijo: float = 1e-4,
    contraction: float = 0.5,
    eigenvalue_floor: float = 1e-6,
) -> OptimizationResult:
    """Minimize a smooth objective with a regularized, line-searched Newton step."""
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a finite one-dimensional array")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("tolerance must be positive and max_iterations at least one")

    history: list[dict[str, float]] = []
    for iteration in range(max_iterations + 1):
        value = float(f(x))
        grad = gradient(x) if gradient else _gradient(f, x)
        grad = np.asarray(grad, dtype=float)
        norm = float(np.linalg.norm(grad))
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            return OptimizationResult(x, value, norm, iteration, False, "non-finite objective or gradient", tuple(history))
        if norm <= tolerance:
            return OptimizationResult(x, value, norm, iteration, True, "gradient tolerance reached", tuple(history))
        if iteration == max_iterations:
            break

        raw_hessian = hessian(x) if hessian else _hessian(f, x)
        stable_hessian, shift = _positive_definite(np.asarray(raw_hessian), eigenvalue_floor)
        try:
            direction = np.linalg.solve(stable_hessian, -grad)
        except np.linalg.LinAlgError:
            direction = -grad
        if float(grad @ direction) >= 0:
            direction = -grad

        step_size = 1.0
        slope = float(grad @ direction)
        while step_size > 1e-12 and f(x + step_size * direction) > value + armijo * step_size * slope:
            step_size *= contraction
        if step_size <= 1e-12:
            return OptimizationResult(x, value, norm, iteration, False, "line search failed", tuple(history))
        history.append({"iteration": float(iteration), "objective": value, "gradient_norm": norm, "step_size": step_size, "hessian_shift": shift})
        x = x + step_size * direction

    final_value = float(f(x))
    final_grad = gradient(x) if gradient else _gradient(f, x)
    return OptimizationResult(x, final_value, float(np.linalg.norm(final_grad)), max_iterations, False, "maximum iterations reached", tuple(history))
