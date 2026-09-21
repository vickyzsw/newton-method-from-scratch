# Safeguarded Newton Optimization

A from-scratch multivariate Newton optimizer designed to remain usable when a
textbook Newton step is unstable. The implementation supports analytic or
central finite-difference derivatives, Hessian regularization, descent
safeguards, Armijo backtracking, and iteration-level diagnostics.

## Why this project

Newton's method can converge rapidly near a well-behaved optimum, but a
singular or indefinite Hessian can send the update uphill. This implementation
shifts the Hessian eigenvalues when needed, falls back to steepest descent if
the proposed direction is not a descent direction, and uses a line search
before accepting a step.

## Quick start

```python
import numpy as np
from safeguarded_newton import minimize

def rosenbrock(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2

result = minimize(rosenbrock, np.array([-1.2, 1.0]))
print(result.x, result.fun, result.converged)
```

## Validation

The test suite covers an analytic quadratic, the Rosenbrock function using
numerical derivatives, an indefinite-Hessian objective, and invalid input.
Run `python -m pytest` and `python -m ruff check .` after installing the `dev`
extra. The optimizer reports convergence status rather than silently returning
an unconverged iterate.

## Scope

This is an educational numerical-optimization implementation, not a replacement
for mature scientific libraries. It emphasizes transparent safeguards and
diagnostics that can be inspected in `OptimizationResult.history`.

