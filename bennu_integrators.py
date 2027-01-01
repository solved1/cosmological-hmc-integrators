"""Bennu integrators extracted from Notebook 2b, with explicit initial states.
All forces use the STM measurement Jacobian. Processor exits are adjoints,
not inverses. Force counts exclude energy and reference diagnostics.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from time import perf_counter
import bennu_model as bm

_WHITENING = bm.S @ bm.W


def posterior_force_stm(q):

    # Transform to physical coordinates
    theta = bm.theta_from_whitened(q)

    # Predicted observations and measurement Jacobian
    angles, J = bm.predict_angles_and_jacobian(theta)

    # Wrapped angular residuals
    residuals = bm.wrap_angle(angles - bm.alpha_obs)

    # Likelihood gradient
    grad_likelihood = (
        J.T @ residuals / bm.sigma_alpha**2
    )

    # Gaussian prior gradient
    grad_prior = (
        (theta - bm.theta_ref) / bm.prior_std**2
    )

    # Total gradient in physical coordinates
    grad_theta = grad_likelihood + grad_prior

    # Transform gradient to whitened coordinates
    return -_WHITENING.T @ grad_theta

def fictitious_dynamics(t, state):
    q = state[:4]
    p = state[4:]

    return np.concatenate([
        p,
        posterior_force_stm(q)
    ])

def hamiltonian(q, p):
    return (
        0.5 * np.dot(p, p)
        + bm.whitened_potential(q)
    )

def leapfrog_step(q, p, F, h):

    # Half kick
    p_half = p + 0.5 * h * F

    # Full drift
    q_new = q + h * p_half

    # Evaluate force at the new position
    F_new = posterior_force_stm(q_new)

    # Half kick
    p_new = p_half + 0.5 * h * F_new

    return q_new, p_new, F_new

def goldilocks_condition(b, h):
    return (
        4*b**2 - 6*b + 1
        - h**2 * b**2 * (2*b - 1)
    )

def goldilocks_coefficient(h):
    return brentq(
        goldilocks_condition,
        (3 - np.sqrt(5)) / 4,
        0.25,
        args=(h,)
    )

def goldilocks_step(q, p, F, h, b):

    # First kick
    p1 = p + b * h * F

    # First drift
    q1 = q + 0.5 * h * p1

    # Central kick
    F_mid = posterior_force_stm(q1)
    p2 = p1 + (1 - 2*b) * h * F_mid

    # Second drift
    q_new = q1 + 0.5 * h * p2

    # Final kick
    F_new = posterior_force_stm(q_new)
    p_new = p2 + b * h * F_new

    return q_new, p_new, F_new

def perturbation_force(q):
    return posterior_force_stm(q) + q

def harmonic_rotation(q, p, h):

    c = np.cos(h)
    s = np.sin(h)

    q_new = c*q + s*p
    p_new = c*p - s*q

    return q_new, p_new

def krk_step(q, p, F, h):

    # Half perturbation kick
    p_half = p + 0.5*h*F

    # Exact harmonic rotation
    q_new, p_rot = harmonic_rotation(q, p_half, h)

    # Evaluate the perturbation at the new position
    F_new = perturbation_force(q_new)

    # Half perturbation kick
    p_new = p_rot + 0.5*h*F_new

    return q_new, p_new, F_new

def rkr_step(q, p, h):

    # Half harmonic rotation
    q_half, p_half = harmonic_rotation(q, p, 0.5*h)

    # Full perturbation kick
    F_mid = perturbation_force(q_half)
    p_kick = p_half + h*F_mid

    # Half harmonic rotation
    q_new, p_new = harmonic_rotation(
        q_half, p_kick, 0.5*h
    )

    return q_new, p_new

def rkrkr_step(q, p, h, a):

    # First harmonic rotation
    q, p = harmonic_rotation(q, p, a*h)

    # First perturbation kick
    p = p + 0.5*h*perturbation_force(q)

    # Central harmonic rotation
    q, p = harmonic_rotation(q, p, (1-2*a)*h)

    # Second perturbation kick
    p = p + 0.5*h*perturbation_force(q)

    # Final harmonic rotation
    q, p = harmonic_rotation(q, p, a*h)

    return q, p

def directional_curvature(q, p, delta=1e-3):

    F_plus = perturbation_force(q + delta*p)
    F_minus = perturbation_force(q - delta*p)

    directional_derivative = (
        F_plus - F_minus
    ) / (2*delta)

    return -np.dot(p, directional_derivative)

def alpha_rkrkr(a):
    return (6*a**2 - 6*a + 1)/12

def beta_rkrkr(a):
    return (6*a - 1)/24

def harmonic_processor(q, p, h, c, d):
    p = p + d*h*perturbation_force(q)
    q, p = harmonic_rotation(q, p, c*h)

    p = p - d*h*perturbation_force(q)
    q, p = harmonic_rotation(q, p, -c*h)

    return q, p

def harmonic_processor_adjoint(q, p, h, c, d):
    q, p = harmonic_rotation(q, p, -c*h)
    p = p - d*h*perturbation_force(q)

    q, p = harmonic_rotation(q, p, c*h)
    p = p + d*h*perturbation_force(q)

    return q, p

def krkrk_step(q, p, F, h, b):

    p = p + b*h*F

    q, p = harmonic_rotation(q, p, h/2)

    F_mid = perturbation_force(q)
    p = p + (1 - 2*b)*h*F_mid

    q, p = harmonic_rotation(q, p, h/2)

    F_new = perturbation_force(q)
    p = p + b*h*F_new

    return q, p, F_new

def alpha_krkrk(b):
    return (6*b - 1) / 24

def beta_krkrk(b):
    return (6*b**2 - 6*b + 1) / 12

def rms_error(x):
    return np.sqrt(np.mean(x**2))

def harmonic_processor_even(q, p, h, c, d):

    tau = h / np.sqrt(2)

    q, p = harmonic_processor(q, p, tau, c, d)
    q, p = harmonic_processor(q, p, -tau, c, d)

    return q, p

def harmonic_processor_even_adjoint(q, p, h, c, d):

    tau = h / np.sqrt(2)

    q, p = harmonic_processor_adjoint(q, p, -tau, c, d)
    q, p = harmonic_processor_adjoint(q, p, tau, c, d)

    return q, p

def bracket_values(q, p, delta=1e-3):
    """Return C1, C2 using the Notebook 2b directional difference."""
    F = perturbation_force(q)
    return directional_curvature(q, p, delta) + np.dot(q, F), np.dot(F, F)


def reference_trajectory(q0, p0, times, rtol=1e-10, atol=1e-12):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must start at zero and increase")
    sol = solve_ivp(fictitious_dynamics, (0, times[-1]),
                    np.concatenate([q0, p0]), method="DOP853",
                    t_eval=times, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return {"t": times, "q": sol.y[:4].T, "p": sol.y[4:].T,
            "force_evaluations": sol.nfev}


def integrate(q0, p0, h, n_steps, method, *, a=None, b=None,
              processor=None, c=None, d=None, history=False):
    """Fixed-length map. With history=False, apply exit only at endpoint.

    method: leapfrog, goldilocks, KRK, RKR, RKRKR, KRKRK, yoshida.
    processor: None, 'original', or 'cubic_cancelled' (harmonic methods only).
    a/b and processor coefficients must be fixed independently of the proposal.
    Returned q,p are endpoint vectors unless history=True, then arrays of states.
    Yoshida is a newly added standard triple-jump LF baseline, not from 2b.
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1 or not np.isfinite(h) or h == 0:
        raise ValueError("Require positive integer n_steps and finite nonzero h")
    q, p = np.array(q0, dtype=float, copy=True), np.array(p0, dtype=float, copy=True)
    if q.shape != (4,) or p.shape != (4,):
        raise ValueError("Expected four-dimensional q and p")
    methods = ('leapfrog', 'goldilocks', 'KRK', 'RKR', 'RKRKR', 'KRKRK', 'yoshida')
    if method not in methods:
        raise ValueError(f"Unknown method: {method}")
    if method == 'RKRKR' and a is None:
        raise ValueError("RKRKR requires a")
    if method == 'KRKRK' and b is None:
        raise ValueError("KRKRK requires b")
    if method == 'goldilocks' and b is None:
        b = goldilocks_coefficient(h)
    processors = {None: (None, None, 0),
                  'original': (harmonic_processor, harmonic_processor_adjoint, 2),
                  'cubic_cancelled': (harmonic_processor_even, harmonic_processor_even_adjoint, 4)}
    if processor not in processors:
        raise ValueError("Unknown processor")
    entrance, exit_map, pc = processors[processor]
    if pc and (method not in ('KRK', 'RKR', 'RKRKR', 'KRKRK') or c is None or d is None):
        raise ValueError("Harmonic processing requires harmonic kernel and c,d")
    if history:
        qs, ps = [q.copy()], [p.copy()]
    start = perf_counter()
    if pc:
        q, p = entrance(q, p, h, c, d)
    cached = method in ('leapfrog', 'goldilocks', 'KRK', 'KRKRK', 'yoshida')
    if cached:
        F = (perturbation_force if method in ('KRK', 'KRKRK') else posterior_force_stm)(q)
    calls_per_step = dict(leapfrog=1, goldilocks=2, KRK=1, RKR=1, RKRKR=2, KRKRK=2, yoshida=3)[method]
    for i in range(n_steps):
        if method == 'leapfrog':
            q,p,F = leapfrog_step(q,p,F,h)
        elif method == 'goldilocks':
            q,p,F = goldilocks_step(q,p,F,h,b)
        elif method == 'KRK':
            q,p,F = krk_step(q,p,F,h)
        elif method == 'RKR':
            q,p = rkr_step(q,p,h)
        elif method == 'RKRKR':
            q,p = rkrkr_step(q,p,h,a)
        elif method == 'KRKRK':
            q,p,F = krkrk_step(q,p,F,h,b)
        else:
            w = 1/(2-2**(1/3))
            for weight in (w, 1-2*w, w):
                q,p,F = leapfrog_step(q,p,F,h*weight)
        if history or i == n_steps-1:
            qo,po = exit_map(q.copy(),p.copy(),h,c,d) if pc else (q.copy(),p.copy())
            if history:
                qs.append(qo); ps.append(po)
    result = dict(method=method, h=h, a=a, b=b, processor=processor,
                  q=np.array(qs) if history else qo, p=np.array(ps) if history else po,
                  runtime=perf_counter()-start,
                  force_evaluations=n_steps*calls_per_step+int(cached)+2*pc,
                  diagnostic_force_evaluations=pc*(n_steps-1) if history else 0)
    if history:
        result['t'] = h*np.arange(n_steps+1)
    return result

