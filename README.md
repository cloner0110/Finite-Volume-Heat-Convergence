# Finite Volume Heat Convergence

A compact Python experiment that compares second- and fourth-order
finite-volume spatial discretisations for the one-dimensional heat equation.

## Problem

The solver evolves the periodic heat equation

$$
\frac{\partial u}{\partial t}
= \alpha \frac{\partial^2 u}{\partial x^2},
\qquad x \in [0, 1],
$$

with the initial condition

$$
u(x,0) = \sin(2\pi x).
$$

The exact solution is

$$
u(x,t) = e^{-4\pi^2\alpha t}\sin(2\pi x).
$$

The finite-volume unknowns are cell averages. Periodic boundaries keep the
focus on the spatial discretisation rather than boundary closures.

## Methods

- Second-order face gradient, followed by finite-volume flux divergence.
- Fourth-order face gradient, followed by the same conservative divergence.
- Classical fourth-order Runge--Kutta time integration.
- A time step of `dt = 0.1 * dx**2 / alpha`, so the RK4 temporal error is
  much smaller than the spatial error in the convergence study.

## Run

```bash
uv sync
uv run python main.py
```

The program prints final-time relative errors and observed convergence orders.
It also displays and saves `convergence.png`.

## Result

The plot compares final-time errors for both discretisations. On mesh
refinement, the second-order error should decrease approximately as
`O(dx**2)`, while the fourth-order error should decrease approximately as
`O(dx**4)`.

![Second- versus fourth-order convergence plot](convergence.png)

