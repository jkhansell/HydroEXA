import numpy as np
import functools
from scipy.optimize import fsolve

g = 9.81 #gravity

def solve_polynomial_numerically(hl, hr):
    # Fallback to fsolve if polynomial root finding fails or selects an unphysical one
    def equation_for_cm(cm, g, hlt, hrt):

        cr = np.sqrt(g*hrt)
        cl = np.sqrt(g*hlt)

        term1 = -8 * cr**2 * cm**2 * (cl - cm)**2
        term2 = (cm**2 - cr**2)**2 * (cm**2 + cr**2)
        return term1 + term2

    func_to_solve_cm = functools.partial(equation_for_cm, g=g, hlt=hl, hrt=hr)
    initial_guess_cm = (np.sqrt(g * hl) + np.sqrt(g * hr))
    c_m = fsolve(func_to_solve_cm, initial_guess_cm)
    print("Obtained c_m: {}".format(c_m))

    return c_m[0]


def is_dry_bed(hr):
    """True when the downstream depth selects the dry-bed Ritter branch."""
    return float(hr) <= 0.0


def _still_initial_dam(t, x, hl, hr, x0):
    """Exact state at t = 0 before either wave has moved."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= x0, hl, hr), np.zeros_like(x)


def dry_front_position(t, hl=0.005, x0=5.0, L=None):
    """Ritter dry-bed front x_B(t) = x0 + 2 t sqrt(g h_l)."""
    if t <= 0.0:
        return float(x0)
    xb = x0 + 2.0 * t * np.sqrt(g * hl)
    if L is not None:
        xb = float(np.clip(xb, 0.0, L))
    return float(xb)


def dry_rarefaction_tail_position(t, hl=0.005, x0=5.0, L=None):
    """Ritter dry-bed rarefaction tail x_A(t) = x0 - t sqrt(g h_l)."""
    if t <= 0.0:
        return float(x0)
    xa = x0 - t * np.sqrt(g * hl)
    if L is not None:
        xa = float(np.clip(xa, 0.0, L))
    return float(xa)


def dambreak_on_dry_no_friction_analytical(t, x, L=10, hl=0.005, hr=0.0, x0=5):
    """Exact Ritter solution for a dam break onto a dry, flat, frictionless bed.

    SWASHES Physics/1/dambreak_sd dry-bed case (h_R = 0): a self-similar
    rarefaction fan between x_A(t) = x0 - t sqrt(g h_L) and
    x_B(t) = x0 + 2 t sqrt(g h_L), with undisturbed h_L to the left and dry
    bed (h = 0) to the right.  At t = 0 the solution is the sharp initial dam.
    """
    x = np.asarray(x, dtype=float)
    if t <= 0.0:
        return _still_initial_dam(t, x, hl, hr, x0)

    c_l = np.sqrt(g * hl)
    xa = x0 - t * c_l
    xb = x0 + 2.0 * t * c_l

    h_fan = (4.0 / (9.0 * g)) * (c_l - (x - x0) / (2.0 * t)) ** 2
    u_fan = (2.0 / 3.0) * ((x - x0) / t + c_l)

    h = np.where(x <= xa, hl, np.where(x <= xb, h_fan, hr))
    u = np.where(x < xa, 0.0, np.where(x <= xb, u_fan, 0.0))
    return h, u


def dambreak_on_wet_no_friction_analytical(t, x, L=10, hl=0.005, hr=0.001, x0=5):
    # Specifically designed to test SWE solver only
    # SWASHES

    x = np.asarray(x, dtype=float)
    if t <= 0.0:
        return _still_initial_dam(t, x, hl, hr, x0)

    cm = solve_polynomial_numerically(hl, hr)

    xat = lambda t: x0 - t*np.sqrt(g*hl)
    xbt = lambda t: x0 + t*(2*np.sqrt(g*hl)-3*cm)
    xct = lambda t: x0 + t*(2*cm**2*(np.sqrt(g*hl)-cm))/(cm**2-g*hr)

    h_1 = lambda t, x: hl
    h_2 = lambda t, x: (4/(9*g))*(np.sqrt(g*hl)-(x - x0)/(2*t))**2
    h_3 = lambda t, x: cm**2/g
    h_4 = lambda t, x: hr

    u_1 = lambda t, x: 0
    u_2 = lambda t, x: (2/3)*((x-x0)/t + np.sqrt(g*hl))
    u_3 = lambda t, x: 2*(np.sqrt(g*hl)-cm)
    u_4 = lambda t, x: 0

    h = np.where(
        x <= xat(t), h_1(t,x), np.where(
            (xat(t) <= x) & (x <= xbt(t)), h_2(t,x), np.where(
                (xbt(t) <= x) & (x <= xct(t)), h_3(t,x), np.where(
                    xct(t) <= x, h_4(t,x), h_4(t,x)
                )
            )
        )
    )

    u = np.where(
        x <= xat(t), u_1(t,x), np.where(
            (xat(t) <= x) & (x <= xbt(t)), u_2(t,x), np.where(
                (xbt(t) <= x) & (x <= xct(t)), u_3(t,x), np.where(
                    xct(t) <= x, u_4(t,x), u_4(t,x)
                )
            )
        )
    )

    return h, u


def dambreak_no_friction_analytical(t, x, L=10, hl=0.005, hr=0.001, x0=5):
    """Dispatch to the SWASHES wet (h_R > 0) or dry (h_R = 0) dam-break solution."""
    if is_dry_bed(hr):
        return dambreak_on_dry_no_friction_analytical(
            t, x, L=L, hl=hl, hr=hr, x0=x0)
    return dambreak_on_wet_no_friction_analytical(
        t, x, L=L, hl=hl, hr=hr, x0=x0)
