"""Robust portfolio rules: Anderson & Cheng (2016), Section 5.

The investor fears the forecast f of the next excess returns is wrong and
lets nature tilt it, at an entropy cost 1/tau (eqs. 15-17). For mean-variance
preferences (risk aversion theta) the portfolio phi solves (eq. 18)

    max_phi  phi' mu_hat - (1/tau) log E_f[exp(-tau phi'z + theta tau/2 (phi'z)^2)],

with z = R_{t+1} - mu_hat (R_f is left out: it doesn't move the maximiser).
When f is a mixture of normals N(mu_m, Sigma_bar_m) with probabilities P_m
(A&C's robust Bayesian averaging, eq. 19) the expectation is sum_m P_m U_m
(eq. 20), with the closed form (eq. 21)

    U_m = q_m^(-1/2) exp[(tau^2 s_m - 2 tau xi_m + theta tau xi_m^2) / (2 q_m)],
    q_m = 1 - theta tau s_m,  s_m = phi' Sigma_bar_m phi,  xi_m = phi'(mu_m - mu_hat),

and U_m = +inf (the objective is -inf) when q_m <= 0: a ceiling on the
portfolio variance under every model. A forecast without a mixture is one
normal N(mu_hat, Sigma_hat) (A&C Section 6.8: robust rolling, historical,
Jorion, Kan-Zhou); then xi = 0 and the objective is
phi' mu_hat + log(q) / (2 tau) - tau s / (2 q). As tau -> 0 both give the
Markowitz weights. Derivations: the notes after (18), (21) and in 6.8 of
papers/anderson_cheng_2016.tex.

Mixture format: forecast["mixture"] (optional, in memory only, never saved),
one entry per row, (probs (M,), mus (M, n), sigma_bars (M, n, n));
bayesian_averaging.run_core(keep_mixture=True) fills it.

robust_objective      — eqs. (18) + (20) + (21) and its gradient, one date
robust_step           — its maximiser at one date (SLSQP), unconstrained or
                        long-only (w >= 0, sum(w) = 1, as markowitz_long_only)
robust_unconstrained, robust_long_only — the portfolio rules: forecast ->
                        weights, like the Markowitz ones (weight_rules)

Floor: the optimiser may try points with some q_m <= 0 on its way; there q_m
is floored at Q_FLOOR so the objective stays finite. The constraints
q_m >= Q_FLOOR keep the solution inside, where the floor is never used
(and a returned solution with some q_m <= 0 counts as a failure).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
from scipy.special import logsumexp

from possibilistic_portfolio.config import THETA
from possibilistic_portfolio.weight_rules import weights_from_forecast

Q_FLOOR = 1e-9  # q_m kept >= this (see the module docstring)
Mixture = tuple[np.ndarray, np.ndarray, np.ndarray]  # (probs, mus, sigma_bars)


def mixture_at(forecast: dict, t: int) -> Mixture:
    """Row t of the forecast as a mixture: its pool if it carries one,
    else one normal N(mu_hat, sigma_hat) with probability 1."""
    if forecast.get("mixture") is not None:
        return forecast["mixture"][t]
    return (
        np.ones(1),
        forecast["mu_hat"][t][None, :],
        forecast["sigma_hat"][t][None, :, :],
    )


def _value_and_grad(
    phi: np.ndarray,
    mixture: Mixture,
    mu_hat: np.ndarray,
    theta: float,
    tau: float,
    q_floor: float | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Objective (18), its gradient, and q_m. With q_floor None, any
    q_m <= 0 gives -inf; otherwise q_m is floored there."""
    probs, mus, sigma_bars = mixture
    a = sigma_bars @ phi  # (M, n): Sigma_bar_m phi
    d = mus - mu_hat  # (M, n)
    s = a @ phi  # phi' Sigma_bar_m phi
    xi = d @ phi
    q = 1.0 - theta * tau * s
    if q_floor is None:
        if (q <= 0).any():
            return -np.inf, np.full_like(phi, np.nan), q
        qq = q
    else:
        qq = np.maximum(q, q_floor)
    num = tau**2 * s - 2 * tau * xi + theta * tau * xi**2
    log_u = -0.5 * np.log(qq) + num / (2 * qq)  # eq. (21)
    with np.errstate(divide="ignore"):
        log_w = np.log(probs) + log_u
    total = logsumexp(log_w)  # log sum_m P_m U_m, eq. (20)
    w = np.exp(log_w - total)  # each model's share of the sum
    grad_log_u = (
        (theta * tau / qq)[:, None] * a
        + (tau**2 * a - tau * d + (theta * tau * xi)[:, None] * d) / qq[:, None]
        + (theta * tau * num / qq**2)[:, None] * a
    )
    value = float(phi @ mu_hat - total / tau)
    return value, mu_hat - (w @ grad_log_u) / tau, q


def robust_objective(
    phi: np.ndarray,
    mixture: Mixture,
    mu_hat: np.ndarray,
    theta: float,
    tau: float,
) -> tuple[float, np.ndarray]:
    """A&C (18) with (20)-(21) at one date, without R_f: (value, gradient).
    -inf (gradient NaN) when some q_m <= 0."""
    value, grad, _ = _value_and_grad(phi, mixture, mu_hat, theta, tau, None)
    return value, grad


def robust_step(
    mixture: Mixture,
    mu_hat: np.ndarray,
    theta: float,
    tau: float,
    *,
    long_only: bool = False,
    w0: np.ndarray | None = None,
) -> np.ndarray:
    """Robust weights at one date: the maximiser of robust_objective.

    Unconstrained, or long-only (w >= 0, sum(w) = 1). w0 is the starting
    point (default 1/N); unconstrained, it is scaled down first if needed so
    the start has every q_m >= 1/2. Returns NaN weights if the optimiser
    fails or ends outside q_m > 0.
    """
    probs, mus, sigma_bars = mixture
    n = len(mu_hat)
    x0 = np.ones(n) / n if w0 is None else np.array(w0, dtype=float)
    if not long_only:
        s_max = float(np.max(sigma_bars @ x0 @ x0))
        if theta * tau * s_max > 0.5:
            x0 *= np.sqrt(0.5 / (theta * tau * s_max))

    def neg(phi: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad, _ = _value_and_grad(
            phi, mixture, mu_hat, theta, tau, Q_FLOOR
        )
        return -value, -grad

    # q_m >= Q_FLOOR for every model m
    constraints: list[LinearConstraint | NonlinearConstraint] = [
        NonlinearConstraint(
            lambda phi: 1.0 - theta * tau * (sigma_bars @ phi @ phi),
            Q_FLOOR,
            np.inf,
            jac=lambda phi: -2.0 * theta * tau * (sigma_bars @ phi),
        )
    ]
    bounds = None
    if long_only:  # w >= 0, sum(w) = 1
        bounds = [(0.0, None)] * n
        constraints.append(LinearConstraint(np.ones((1, n)), 1.0, 1.0))
    result = minimize(
        neg,
        x0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    q = 1.0 - theta * tau * (sigma_bars @ result.x @ result.x)
    if not result.success or (q <= 0).any():
        return np.full(n, np.nan)
    return result.x


def _robust_rule(
    forecast: dict,
    returns_df: pd.DataFrame,
    start: int,
    theta: float,
    tau: float,
    long_only: bool,
) -> pd.DataFrame:
    if tau <= 0:
        raise ValueError(
            f"tau (model uncertainty aversion) must be > 0, got {tau}"
        )
    mu = forecast["mu_hat"]
    return weights_from_forecast(
        forecast,
        returns_df,
        start,
        theta,
        lambda t, w_prev: robust_step(
            mixture_at(forecast, t),
            mu[t],
            theta,
            tau,
            long_only=long_only,
            w0=w_prev,
        ),
        "robust",
    )


def robust_unconstrained(
    forecast: dict,
    returns_df: pd.DataFrame,
    start: int,
    theta: float = THETA,
    *,
    tau: float,
) -> pd.DataFrame:
    """Robust weights of a forecast, short selling allowed (A&C 5.2, 6.8)."""
    return _robust_rule(forecast, returns_df, start, theta, tau, False)


def robust_long_only(
    forecast: dict,
    returns_df: pd.DataFrame,
    start: int,
    theta: float = THETA,
    *,
    tau: float,
) -> pd.DataFrame:
    """Robust weights of a forecast, w >= 0 and sum(w) = 1, like
    markowitz_long_only. (A&C 6.9, eq. 26, allow sum(w) <= 1, the rest in
    the risk-free asset; ours is fully invested, so robust and nonrobust
    long-only stay comparable.)"""
    return _robust_rule(forecast, returns_df, start, theta, tau, True)
