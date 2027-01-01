"""Shared Bennu model extracted from 02a_Bennu_orbit.ipynb.
Original finite-difference MAP and whitening retained for comparison.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


# Source notebook cell index 10
mu = 4.892

R_bennu = 246.0

# Source notebook cell index 11
def orbital_dynamics(t, state):
    x, y, vx, vy = state

    r = np.sqrt(x**2 + y**2)

    ax = -mu * x / r**3
    ay = -mu * y / r**3

    return np.array([vx, vy, ax, ay])

# Source notebook cell index 12
r0 = 500.0

v_circular = np.sqrt(mu / r0)

v0 = 1.1 * v_circular

state0 = np.array([r0, 0.0, 0.0, v0])

# Source notebook cell index 16
epsilon = v0**2 / 2 - mu / r0

a = -mu / (2 * epsilon)

T_orbit = 2 * np.pi * np.sqrt(a**3 / mu)

# Source notebook cell index 31
r_observer = 1000.0

omega_observer = np.sqrt(mu / r_observer**3)

phi_observer = np.pi / 6

def observer_position(t):
    angle = omega_observer * t + phi_observer

    xs = r_observer * np.cos(angle)
    ys = r_observer * np.sin(angle)

    return np.array([xs, ys])

T_observer = 2 * np.pi / omega_observer

# Source notebook cell index 32
T_obs = 3600.0

n_obs = 21

t_obs = np.linspace(0, T_obs, n_obs)

particle_obs = solve_ivp(
    orbital_dynamics,
    t_span=(0, T_obs),
    y0=state0,
    method="DOP853",
    t_eval=t_obs,
    rtol=1e-12,
    atol=1e-12
)

assert particle_obs.success, particle_obs.message

r_particle = particle_obs.y[:2]

r_spacecraft = observer_position(t_obs)

r_relative = r_particle - r_spacecraft

alpha_true = np.arctan2(
    r_relative[1],
    r_relative[0]
)

# Source notebook cell index 40
rng = np.random.default_rng(42)

sigma_alpha_deg = 0.01

sigma_alpha = np.deg2rad(sigma_alpha_deg)

def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

alpha_obs = wrap_angle(
    alpha_true + rng.normal(0, sigma_alpha, n_obs)
)

angular_error = wrap_angle(alpha_obs - alpha_true)

# Source notebook cell index 46
def predict_angles(theta):

    sol = solve_ivp(
        orbital_dynamics,
        t_span=(0, T_obs),
        y0=theta,
        method="DOP853",
        t_eval=t_obs,
        rtol=1e-12,
        atol=1e-12
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    relative = sol.y[:2] - r_spacecraft

    return np.arctan2(relative[1], relative[0])

alpha_pred = predict_angles(state0)

# Source notebook cell index 50
def measurement_jacobian(theta):

    steps = np.array([0.01, 0.01, 1e-6, 1e-6])

    J = np.zeros((n_obs, 4))

    for j in range(4):

        delta = np.zeros(4)
        delta[j] = steps[j]

        alpha_plus = predict_angles(theta + delta)
        alpha_minus = predict_angles(theta - delta)

        J[:, j] = (
            wrap_angle(alpha_plus - alpha_minus)
            / (2 * steps[j])
        )

    return J

# Source notebook cell index 57
parameter_scales = np.array([
    10.0, 10.0, 0.001, 0.001
])

S = np.diag(parameter_scales)

# Source notebook cell index 66
def measurement_residuals(theta):
    alpha_pred = predict_angles(theta)
    return wrap_angle(alpha_pred - alpha_obs) / sigma_alpha

def negative_log_likelihood(theta):
    residuals = measurement_residuals(theta)
    return 0.5 * np.sum(residuals**2)

# Source notebook cell index 126
theta_ref = np.array([
    510.0,
    -10.0,
    0.002,
    0.105
])

prior_std = np.array([
    30.0,
    30.0,
    0.01,
    0.01
])

C_prior = np.diag(prior_std**2)

def prior_residuals(theta):
    return (theta - theta_ref) / prior_std

def negative_log_prior(theta):
    residuals = prior_residuals(theta)
    return 0.5 * np.dot(residuals, residuals)

# Source notebook cell index 128
def posterior_potential(theta):
    return (
        negative_log_likelihood(theta)
        + negative_log_prior(theta)
    )

def posterior_residuals(theta):
    return np.concatenate([
        measurement_residuals(theta),
        prior_residuals(theta)
    ])

# Source notebook cell index 134
def theta_from_scaled(z):
    return theta_ref + S @ z

def scaled_posterior_residuals(z):
    return posterior_residuals(theta_from_scaled(z))

map_result = least_squares(
    scaled_posterior_residuals,
    x0=np.zeros(4),
    jac="3-point",
    ftol=1e-9,
    xtol=1e-9,
    gtol=1e-9,
    max_nfev=500
)

if not map_result.success:
    raise RuntimeError(map_result.message)

z_map = map_result.x

theta_map = theta_from_scaled(z_map)

# Source notebook cell index 146
def scaled_posterior_jacobian(z, delta=1e-4):

    r = scaled_posterior_residuals(z)
    jac = np.empty((len(r), len(z)))

    for j in range(len(z)):

        displacement = np.zeros_like(z)
        displacement[j] = delta

        jac[:, j] = (
            scaled_posterior_residuals(z + displacement)
            - scaled_posterior_residuals(z - displacement)
        ) / (2 * delta)

    return jac

map_refined = least_squares(
    scaled_posterior_residuals,
    x0=z_map,
    jac=scaled_posterior_jacobian,
    ftol=1e-11,
    xtol=1e-11,
    gtol=1e-9,
    max_nfev=500
)

# Source notebook cell index 151
z_map = map_refined.x.copy()

theta_map = theta_from_scaled(z_map)

J_post = scaled_posterior_jacobian(z_map)

U_post, sigma_post, Vt_post = np.linalg.svd(
    J_post,
    full_matrices=False
)

G_post = J_post.T @ J_post

W = Vt_post.T @ np.diag(1 / sigma_post)

def theta_from_whitened(q):
    return theta_from_scaled(z_map + W @ q)

U_map = posterior_potential(theta_map)

def whitened_potential(q):
    return (
        posterior_potential(theta_from_whitened(q))
        - U_map
    )

# Source notebook cell index 157
def harmonic_potential(q):
    return 0.5 * np.dot(q, q)

def perturbation_potential(q):
    return (
        whitened_potential(q)
        - harmonic_potential(q)
    )

# Source notebook cell index 165
def whitened_gradient(q, delta=1e-4):

    gradient = np.zeros_like(q, dtype=float)

    for j in range(len(q)):

        displacement = np.zeros_like(q)
        displacement[j] = delta

        gradient[j] = (
            whitened_potential(q + displacement)
            - whitened_potential(q - displacement)
        ) / (2 * delta)

    return gradient

def posterior_force(q):
    return -whitened_gradient(q)

def hamiltonian(q, p):
    return (
        0.5 * np.dot(p, p)
        + whitened_potential(q)
    )

# Source notebook cell index 222
def dynamics_jacobian(state):
    r_vec = np.asarray(state[:2])
    r = np.linalg.norm(r_vec)

    # Gravitational Jacobian (tidal tensor)
    G = (mu / r**3) * (
        3 * np.outer(r_vec, r_vec) / r**2
        - np.eye(2)
    )

    # Full dynamics Jacobian
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = G

    return A

# Source notebook cell index 224
def augmented_orbital_dynamics(t, Y):
    # Unpack physical state and state transition matrix
    state = Y[:4]
    Phi = Y[4:].reshape(4, 4)

    # Physical orbital dynamics
    dstate_dt = orbital_dynamics(t, state)

    # Variational equations
    A = dynamics_jacobian(state)
    dPhi_dt = A @ Phi

    # Return the augmented derivative
    return np.concatenate([
        dstate_dt,
        dPhi_dt.ravel()
    ])

# Source notebook cell index 231
def predict_angles_and_jacobian(theta):
    # Augmented initial conditions
    Y_initial = np.concatenate([
        theta,
        np.eye(4).ravel()
    ])

    # Integrate physical and variational equations
    sol = solve_ivp(
        augmented_orbital_dynamics,
        (0, T_obs),
        Y_initial,
        method="DOP853",
        t_eval=t_obs,
        rtol=1e-12,
        atol=1e-12
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    # Extract positions and STMs
    positions = sol.y[:2].T
    Phi = sol.y[4:].T.reshape(-1, 4, 4)

    # Relative position with respect to spacecraft
    relative = positions - r_spacecraft.T

    rho_x = relative[:, 0]
    rho_y = relative[:, 1]
    rho_squared = rho_x**2 + rho_y**2

    # Predicted angular observations
    angles = np.arctan2(rho_y, rho_x)

    # Angular derivatives with respect to position
    angle_gradients = np.column_stack([
        -rho_y,
        rho_x
    ]) / rho_squared[:, None]

    # Chain rule at each observation time
    J = np.einsum(
        "ni,nij->nj",
        angle_gradients,
        Phi[:, :2, :]
    )

    return angles, J
