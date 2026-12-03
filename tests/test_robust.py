"""Tests for robust.py — A&C (2016) eqs. (18), (20), (21) as portfolio rules."""

import numpy as np
import pandas as pd
import pytest

from possibilistic_portfolio import bayesian_averaging as ba
from possibilistic_portfolio import robust
from possibilistic_portfolio.predictive import make_predictive
from possibilistic_portfolio.weight_rules import markowitz_step

N = 3


def _pool(M: int = 4, seed: int = 0) -> tuple[robust.Mixture, np.ndarray]:
    """A small valid mixture on daily-return scale, and its pooled mean."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(M))
    mus = rng.normal(5e-4, 3e-4, (M, N))
    sigma_bars = np.array(
        [
            1e-4 * (0.3 * np.ones((N, N)) + (0.7 + 0.2 * m) * np.eye(N))
            for m in range(M)
        ]
    )
    return (probs, mus, sigma_bars), probs @ mus


def test_eq21_matches_monte_carlo():
    """E[exp(-tau phi'z + theta tau/2 (phi'z)^2)] under N(mu_m - mu_hat,
    Sigma_bar_m) equals the closed form U_m of eq. (21)."""
    (probs, mus, sbars), mu_hat = _pool()
    theta, tau = 2.0, 4.0
    phi = np.array([3.0, -2.0, 5.0])
    rng = np.random.default_rng(1)
    for m in range(len(probs)):
        z = rng.multivariate_normal(mus[m] - mu_hat, sbars[m], size=400_000)
        x = z @ phi
        mc = np.exp(-tau * x + theta * tau / 2 * x**2).mean()
        one = (np.ones(1), mus[m][None], sbars[m][None])
        # single component: objective = phi'mu_hat - log(U_m)/tau
        value, _ = robust.robust_objective(phi, one, mu_hat, theta, tau)
        closed = np.exp(tau * (phi @ mu_hat - value))
        assert mc == pytest.approx(closed, rel=2e-3)


def test_gradient_matches_finite_differences():
    mix, mu_hat = _pool()
    phi = np.array([3.0, -2.0, 5.0])
    _, grad = robust.robust_objective(phi, mix, mu_hat, 2.0, 4.0)
    h = 1e-6
    num = [
        (
            robust.robust_objective(phi + h * e, mix, mu_hat, 2.0, 4.0)[0]
            - robust.robust_objective(phi - h * e, mix, mu_hat, 2.0, 4.0)[0]
        )
        / (2 * h)
        for e in np.eye(N)
    ]
    assert np.allclose(grad, num, rtol=1e-5, atol=1e-10)


def test_single_normal_is_the_section_6_8_closed_form():
    """One normal: phi'mu + log(q)/(2 tau) - tau s/(2q), q = 1 - theta tau s."""
    (_, mus, sbars), _ = _pool()
    mu, sigma = mus[0], sbars[0]
    theta, tau = 1.0, 4.0
    phi = np.array([10.0, -4.0, 7.0])
    s = phi @ sigma @ phi
    q = 1 - theta * tau * s
    expected = phi @ mu + np.log(q) / (2 * tau) - tau * s / (2 * q)
    one = (np.ones(1), mu[None], sigma[None])
    value, _ = robust.robust_objective(phi, one, mu, theta, tau)
    assert value == pytest.approx(expected, rel=1e-12)


def test_identical_components_are_one_normal():
    (_, mus, sbars), _ = _pool()
    one = (np.ones(1), mus[0][None], sbars[0][None])
    three = (
        np.full(3, 1 / 3),
        np.repeat(mus[:1], 3, 0),
        np.repeat(sbars[:1], 3, 0),
    )
    phi = np.array([1.0, 2.0, -1.0])
    assert robust.robust_objective(phi, three, mus[0], 1.0, 4.0)[
        0
    ] == pytest.approx(
        robust.robust_objective(phi, one, mus[0], 1.0, 4.0)[0], rel=1e-12
    )


def test_beyond_the_variance_ceiling_is_minus_infinity():
    mix, mu_hat = _pool()
    big = np.full(N, 1e3)  # phi' Sigma_bar phi >> 1/(theta tau)
    value, grad = robust.robust_objective(big, mix, mu_hat, 1.0, 4.0)
    assert value == -np.inf and np.isnan(grad).all()


@pytest.mark.parametrize("tau", [1e-3, 1e-4])
def test_small_tau_gives_markowitz(tau):
    """tau -> 0: the robust portfolio of one normal is Sigma^{-1} mu / theta."""
    (_, mus, sbars), _ = _pool()
    mu, sigma = mus[0], sbars[0]
    one = (np.ones(1), mu[None], sigma[None])
    w = robust.robust_step(one, mu, 1.0, tau)
    m = markowitz_step(mu, sigma, 1.0)
    assert np.allclose(w, m, rtol=50 * tau)


def test_robust_is_more_cautious_than_markowitz():
    """Single normal: the robust portfolio is the Markowitz one scaled down
    (same direction, smaller size); more tau, smaller still."""
    (_, mus, sbars), _ = _pool()
    mu, sigma = mus[0], sbars[0]
    one = (np.ones(1), mu[None], sigma[None])
    m = markowitz_step(mu, sigma, 1.0)
    w2, w8 = (robust.robust_step(one, mu, 1.0, tau) for tau in (2.0, 8.0))
    for w in (w2, w8):
        cos = w @ m / np.linalg.norm(w) / np.linalg.norm(m)
        assert cos == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(w8) < np.linalg.norm(w2) < np.linalg.norm(m)


def test_step_maximises_the_objective():
    mix, mu_hat = _pool()
    w = robust.robust_step(mix, mu_hat, 1.0, 4.0)
    best = robust.robust_objective(w, mix, mu_hat, 1.0, 4.0)[0]
    rng = np.random.default_rng(2)
    for _ in range(200):
        other = w + rng.normal(0, 0.05 * np.abs(w).max(), N)
        assert robust.robust_objective(other, mix, mu_hat, 1.0, 4.0)[0] <= best


def test_long_only_step_is_fully_invested_and_long():
    mix, mu_hat = _pool()
    w = robust.robust_step(mix, mu_hat, 1.0, 4.0, long_only=True)
    assert (w >= -1e-10).all() and w.sum() == pytest.approx(1.0)


# --- the portfolio rules ------------------------------------------------------


def _forecast(T: int = 12) -> tuple[dict, pd.DataFrame]:
    (_, mus, sbars), _ = _pool()
    dates = pd.bdate_range("2000-01-03", periods=T, name="Date")
    mu = np.tile(mus[0], (T, 1))
    sigma = np.tile(sbars[0], (T, 1, 1))
    mu[:3] = np.nan  # no forecast yet
    returns = pd.DataFrame(np.zeros((T, N)), index=dates, columns=list("abc"))
    return make_predictive(mu, sigma, dates), returns


@pytest.mark.parametrize(
    "rule", [robust.robust_unconstrained, robust.robust_long_only]
)
def test_rule_layout_and_rows(rule):
    forecast, returns = _forecast()
    w = rule(forecast, returns, 5, tau=4.0)
    assert w.index.equals(returns.index) and list(w.columns) == list("abc")
    assert w.iloc[:5].isna().all().all() and w.iloc[-1].isna().all()
    assert w.iloc[5:-1].notna().all().all()
    # every row is the one-date step on that row's forecast
    one = robust.mixture_at(forecast, 7)
    long_only = rule is robust.robust_long_only
    assert np.allclose(
        w.iloc[7],
        robust.robust_step(
            one, forecast["mu_hat"][7], 1.0, 4.0, long_only=long_only
        ),
        atol=1e-8,
    )


def test_rule_uses_the_mixture_when_the_forecast_has_one():
    forecast, returns = _forecast()
    mix, mu_hat = _pool()
    forecast["mu_hat"][3:] = mu_hat
    forecast["mixture"] = [None] * 3 + [mix] * 9
    w = robust.robust_unconstrained(forecast, returns, 5, tau=4.0)
    assert np.allclose(
        w.iloc[6], robust.robust_step(mix, mu_hat, 1.0, 4.0), atol=1e-8
    )
    single = robust.robust_step(
        robust.mixture_at({**forecast, "mixture": None}, 6), mu_hat, 1.0, 4.0
    )
    assert not np.allclose(w.iloc[6], single)


@pytest.mark.parametrize("tau", [0.0, -1.0])
def test_nonpositive_tau_raises(tau):
    forecast, returns = _forecast()
    with pytest.raises(ValueError, match="tau"):
        robust.robust_unconstrained(forecast, returns, 5, tau=tau)


def test_bma_keeps_its_pool_only_when_asked():
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(5e-4, 0.01, (80, N)))
    plain = ba.run_core(returns, start=50, burn_in=40)
    kept = ba.run_core(returns, start=50, burn_in=40, keep_mixture=True)
    assert "mixture" not in plain
    for key in ("mu_hat", "sigma_hat"):  # same forecast either way
        assert np.array_equal(plain[key], kept[key], equal_nan=True)
    mix = kept["mixture"]
    assert mix[39] is None and mix[40] is not None
    probs, mus, sbars = mix[60]
    assert probs.sum() == pytest.approx(1.0)
    # the pool's moments are the pooled forecast (A&C eqs. 10-11)
    assert np.allclose(probs @ mus, kept["mu_hat"][60])
    pooled = sum(
        p * (S + np.outer(m, m))
        for p, m, S in zip(probs, mus, sbars, strict=True)
    ) - np.outer(probs @ mus, probs @ mus)
    assert np.allclose(pooled, kept["sigma_hat"][60])
