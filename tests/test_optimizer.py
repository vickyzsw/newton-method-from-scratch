import numpy as np

from safeguarded_newton import minimize


def test_quadratic_with_analytic_derivatives():
    f = lambda x: 0.5 * float((x - np.array([2.0, -1.0])) @ np.diag([2.0, 8.0]) @ (x - np.array([2.0, -1.0])))
    g = lambda x: np.diag([2.0, 8.0]) @ (x - np.array([2.0, -1.0]))
    h = lambda x: np.diag([2.0, 8.0])
    result = minimize(f, np.array([8.0, 5.0]), gradient=g, hessian=h)
    assert result.converged
    assert np.allclose(result.x, [2.0, -1.0], atol=1e-8)


def test_rosenbrock_numerical_derivatives():
    def rosenbrock(x):
        return float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2)

    result = minimize(rosenbrock, np.array([-1.2, 1.0]), tolerance=2e-5)
    assert result.converged
    assert np.allclose(result.x, [1.0, 1.0], atol=2e-3)
    assert result.fun < 1e-8


def test_indefinite_hessian_is_regularized():
    f = lambda x: float(x[0] ** 4 - x[0] ** 2 + 0.1 * x[0])
    result = minimize(f, np.array([0.1]))
    assert result.converged
    assert result.fun < f(np.array([0.1]))
    assert any(row["hessian_shift"] > 0 for row in result.history)


def test_invalid_start_rejected():
    try:
        minimize(lambda x: float(x @ x), np.array([np.nan]))
    except ValueError:
        return
    raise AssertionError("expected ValueError")

