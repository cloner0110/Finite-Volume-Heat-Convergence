from math import pi,cos
import numpy as np
import matplotlib.pyplot as plt
def face_gradient_second_order(u, dx):
    # Find the right-neighbour array.
    # Calculate the gradient at every right face.
    # Return the gradient array.
    right = np.roll(u, -1)
    g = np.empty(len(u),dtype=float)
    g = (right - u)/dx
    return g
def face_gradient_fourth_order(u, dx):
    i1 = np.roll(u,-1)
    i2 = np.roll(u,-2)
    left = np.roll(u,1)
    g = np.empty(len(u),dtype=float)
    g = (left - 15*u + 15*i1 - i2)/(12*dx)
    return g
def rhs_second_order(u, alpha, dx):
    # Calculate all right-face gradients.
    g = face_gradient_second_order(u, dx)
    # Align the corresponding left-face gradients.
    g_left = np.roll(g, 1)
    # Apply the finite-volume balance.
    return (alpha * (g - g_left) / dx)
def rhs_fourth_order(u, alpha, dx):
    # Calculate all right-face gradients.
    g = face_gradient_fourth_order(u, dx)
    # Align the corresponding left-face gradients.
    g_left = np.roll(g, 1)
    # Apply the finite-volume balance.
    return (alpha * (g - g_left) / dx)
def rk4_step(uinit, dt, rhs_function, alpha, dx):
    k1 = rhs_function(uinit,alpha,dx)
    k2 = rhs_function(uinit+(dt*k1/2),alpha,dx)
    k3 = rhs_function(uinit+(dt*k2/2),alpha,dx)
    k4 = rhs_function(uinit+(dt*k3),alpha,dx)
    u_new = uinit + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
    return u_new

def integrate(u_initial, end_time, dt, rhs_function, alpha, dx):
    t=0
    counter = 0
    uold = u_initial.copy()
    while (t<end_time):
        dt_step = min(dt, end_time-t)
        u_new = rk4_step(uold, dt_step, rhs_function, alpha, dx)
        uold = u_new
        counter += 1
        t += dt_step
    return uold, t, counter


def main():
    print("Hello from highorder!")
    length = 1
    alpha = 1
    N = [10,20,30,40,50]
    endTime = 0.01
    dx_values = []
    errors_second = []
    errors_fourth = []
    for element in N:
        dx = length / element
        dt = 0.1*(dx*dx)/alpha
        x = np.empty(element,dtype=float) # cell centre coord
        u = np.empty(element,dtype=float)
        g = np.empty(element,dtype=float)
        for i in range (element):
            x[i] = (i+0.5)*dx
        u = 1/(2*np.pi*dx)*(np.cos(2*np.pi*x - np.pi*dx) - np.cos(2*np.pi*x + np.pi*dx))
        u_second, _, _ = integrate(
            u, endTime, dt, rhs_second_order, alpha, dx
        )

        u_fourth, _, _ = integrate(
            u, endTime, dt, rhs_fourth_order, alpha, dx
        )

        u_exact = np.exp(-4 * np.pi**2 * alpha * endTime) * u

        error_second = (
            np.linalg.norm(u_second - u_exact)
            / np.linalg.norm(u_exact)
        )

        error_fourth = (
            np.linalg.norm(u_fourth - u_exact)
            / np.linalg.norm(u_exact)
        )

        dx_values.append(dx)
        errors_second.append(error_second)
        errors_fourth.append(error_fourth)

        print(
            f"N={element}, "
            f"second={error_second:.6e}, "
            f"fourth={error_fourth:.6e}"
        )
    dx_values = np.array(dx_values)
    errors_second = np.array(errors_second)
    errors_fourth = np.array(errors_fourth)

    orders_second = np.log(
        errors_second[:-1] / errors_second[1:]
    ) / np.log(dx_values[:-1] / dx_values[1:])

    orders_fourth = np.log(
        errors_fourth[:-1] / errors_fourth[1:]
    ) / np.log(dx_values[:-1] / dx_values[1:])

    for N1, N2, order in zip(N[:-1], N[1:], orders_second):
        print(f"Second order, N={N1} to N={N2}: {order:.4f}")

    for N1, N2, order in zip(N[:-1], N[1:], orders_fourth):
        print(f"Fourth order, N={N1} to N={N2}: {order:.4f}")

    reference_second = (
        errors_second[-1] * (dx_values / dx_values[-1])**2
    )

    reference_fourth = (
        errors_fourth[-1] * (dx_values / dx_values[-1])**4
    )

    plt.figure()

    plt.loglog(
        dx_values, errors_second, "o-",
        label="Second-order finite volume"
    )

    plt.loglog(
        dx_values, errors_fourth, "s-",
        label="Fourth-order finite volume"
    )

    plt.loglog(
        dx_values, reference_second, "--",
        label=r"Reference: $O(\Delta x^2)$"
    )

    plt.loglog(
        dx_values, reference_fourth, "--",
        label=r"Reference: $O(\Delta x^4)$"
    )

    plt.gca().invert_xaxis()
    plt.xlabel(r"Cell width $\Delta x$ (coarse → fine)")
    plt.ylabel("Relative error at final time")
    plt.title("Second- versus fourth-order convergence")
    plt.grid(True, which="both", linestyle=":")
    plt.legend()
    plt.savefig("convergence.png", dpi=200, bbox_inches="tight")
    plt.show()






if __name__ == "__main__":
    main()
