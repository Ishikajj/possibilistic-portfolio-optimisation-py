"""Portfolio performance metrics computed from weights and excess returns.

Inputs: weights_df (T, n) and returns_df (T, n) of excess returns. Weights at
t are decided with data up to t and earn the returns at t+1. Metrics are
daily unless ``scaling_factor`` is given (252 = annualised: Sharpe × √252,
turnover × 252). The pipeline passes ``config.SCALING_FACTOR``.

Transaction costs: the return metrics take ``cost``, a proportional cost per
unit of weight traded (5e-4 = 5 bps; default 0 = no costs). The trade made
at t (turnover at t) is paid out of the return at t+1, together with the
return w_t earns; see ``portfolio_returns``. Simplifications: one-way cost,
first purchase free, no shorting or margin fees. Trades are measured from
the drifted weights, see ``daily_turnover``.

portfolio_returns       — return series implied by weights and returns, net of costs.
calculate_sharpe_ratio  — scalar Sharpe, optionally annualised.
rolling_sharpe_ratio    — rolling Sharpe time series, optionally annualised.
certainty_equivalent    — mean-variance certainty equivalent (needs RF).
daily_turnover          — sum of absolute trades at each t, from drifted weights.
average_turnover        — its mean, optionally annualised.
breakeven_cost          — the cost at which the mean net return is zero.
sharpe_difference_test  — GMM / Newey-West test of a Sharpe-ratio difference.
mean_difference_test    — Diebold-Mariano / Newey-West test of a difference in
                          the mean of a per-period score (log-likelihood, turnover).
compare_to_benchmark    — sharpe_difference_test for several strategies vs one benchmark.
"""

import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm


def portfolio_returns(
    returns_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    cost: float = 0.0,
    dropna: bool = True,
) -> pd.Series:
    """Portfolio return series: weights decided at t earn the returns at t+1.

    Returns are matched to the weights by index label and column name. The
    output is indexed by the return period (t+1); with ``dropna=True``
    periods without a weight are dropped.

    With ``cost`` > 0 the return at t+1 is net of the trade made at t:

        r_p,t+1 = w_t' r_{t+1} - cost * daily_turnover_t.

    A trade without a previous weight (the first invested day) is not
    charged.
    """
    returns_aligned = returns_df.loc[weights_df.index, weights_df.columns]
    # w_t moves to row t+1 so it multiplies r_{t+1}; any NaN propagates
    port = (weights_df.shift(1) * returns_aligned).sum(axis=1, skipna=False)
    if cost:
        port = port - cost * _charged_turnover(returns_df, weights_df)
    return port.dropna() if dropna else port


def calculate_sharpe_ratio(
    returns_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    scaling_factor: int | None = None,
    *,
    cost: float = 0.0,
) -> float:
    """Sharpe ratio: mean / sample std of the portfolio excess returns
    (net of ``cost``, see ``portfolio_returns``).

    Daily; with ``scaling_factor`` (e.g. 252) multiplied by √scaling_factor.

    Undefined cases (fewer than 2 valid returns, or constant returns with
    std = 0) return NaN with a RuntimeWarning giving the reason.
    """
    port = portfolio_returns(returns_df, weights_df, cost=cost)

    if len(port) < 2:
        warnings.warn(
            f"sharpe: undefined with {len(port)} valid return(s); "
            "returning NaN",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")

    std = float(port.std(ddof=1))
    if std == 0.0:
        warnings.warn(
            "sharpe: portfolio returns are constant (std = 0); returning NaN",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")

    sharpe_daily = float(port.mean()) / std
    if not scaling_factor:
        return sharpe_daily
    return float(sharpe_daily * np.sqrt(scaling_factor))


def rolling_sharpe_ratio(
    returns_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    window: int,
    scaling_factor: int | None = None,
    min_periods: int | None = None,
    *,
    cost: float = 0.0,
) -> pd.Series:
    """Rolling Sharpe ratio, indexed like ``portfolio_returns`` (net of
    ``cost``).

    Daily; with ``scaling_factor`` (e.g. 252) multiplied by √scaling_factor.

    NaN where the window has fewer than ``min_periods`` returns (warm-up,
    NaN weights; expected, no warning) or zero std (one RuntimeWarning
    with the count).
    """
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}")
    if min_periods is None:
        min_periods = window
    if not 1 <= min_periods <= window:
        raise ValueError(
            f"min_periods must be in [1, window={window}], got {min_periods}"
        )

    port = portfolio_returns(returns_df, weights_df, cost=cost, dropna=False)
    rolling = port.rolling(window=window, min_periods=min_periods)
    rolling_mean = rolling.mean()
    rolling_std = rolling.std(ddof=1)

    zero_std = rolling_std == 0
    if zero_std.any():
        warnings.warn(
            f"rolling_sharpe: {int(zero_std.sum())} of "
            f"{int(rolling_std.notna().sum())} windows have zero std; "
            "set to NaN",
            RuntimeWarning,
            stacklevel=2,
        )
    sharpe = rolling_mean / rolling_std.mask(zero_std)
    if scaling_factor:
        sharpe = sharpe * np.sqrt(scaling_factor)
    return sharpe


def certainty_equivalent(
    returns_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    rf_series: pd.Series,
    theta: float = 1.0,
    *,
    cost: float = 0.0,
) -> float:
    """Certainty equivalent, Anderson & Cheng (2016) eq. (28):

        CE = mean(R_p,t+1) + mean(R_f,t+1) - (theta/2) * Var(R_p,t+1)

    with R_p the excess portfolio return (net of ``cost``, see
    ``portfolio_returns``), Var the sample variance (ddof=1) and R_f taken
    on the same return periods t+1 (matched by index label).
    """
    if theta < 0:
        raise ValueError(f"theta must be >= 0, got {theta}")

    port = portfolio_returns(returns_df, weights_df, cost=cost)
    mean_total = float(port.mean()) + float(rf_series.loc[port.index].mean())
    return mean_total - theta / 2.0 * float(port.var(ddof=1))


def daily_turnover(
    returns_df: pd.DataFrame, weights_df: pd.DataFrame
) -> pd.Series:
    """Turnover at t = sum_i |w_{i,t} - w+_{i,t}|, indexed like the weights.

    w+_t are yesterday's weights after today's returns, before trading
    (DeMiguel, Garlappi & Uppal 2009):

        w+_{i,t} = w_{i,t-1} (1 + r_{i,t}) / (1 + w_{t-1}' r_t).

    The denominator is the growth of wealth. It is used for fully invested
    weights (every row sums to 1). Other weights (unconstrained Markowitz)
    are measured against a fixed capital, denominator 1: their leverage is
    arbitrary (1/theta) and can take wealth below zero, and this is the
    limit of the formula at low leverage, so turnover stays proportional to
    leverage. Excess returns stand in for total ones (error of order rf * r).

    NaN where w_t or w_{t-1} is missing (rows before investment, the first
    invested row and the last row).
    """
    returns_aligned = returns_df.loc[weights_df.index, weights_df.columns]
    # yesterday's holdings at today's prices, per unit of yesterday's wealth
    drifted = weights_df.shift(1) * (1 + returns_aligned)
    if np.allclose(weights_df.dropna().sum(axis=1), 1.0):  # fully invested
        wealth = drifted.sum(axis=1, skipna=False)
        drifted = drifted.div(wealth, axis=0)
    # skipna=False: a NaN row must stay NaN (not 0)
    return (weights_df - drifted).abs().sum(axis=1, skipna=False)


def _charged_turnover(
    returns_df: pd.DataFrame, weights_df: pd.DataFrame
) -> pd.Series:
    """Turnover paid out of the return at t+1, indexed by t+1 like
    ``portfolio_returns``; 0 where there is no trade to charge."""
    return daily_turnover(returns_df, weights_df).shift(1).fillna(0.0)


def average_turnover(
    returns_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    scaling_factor: int | None = None,
) -> float:
    """Mean of ``daily_turnover`` over the periods where it exists.

    Multiply by scaling_factor (e.g. 252) to annualise.
    """
    daily = daily_turnover(returns_df, weights_df).dropna()
    if daily.empty:
        return float("nan")
    to = float(daily.mean())
    if scaling_factor:
        to *= scaling_factor
    return to


def breakeven_cost(returns_df: pd.DataFrame, weights_df: pd.DataFrame) -> float:
    """The cost at which the mean net return (``portfolio_returns``) is zero:
    mean gross return / mean charged turnover, over the same return periods.

    In the units of ``cost`` (multiply by 1e4 for bps). Scale-free: leverage
    multiplies both. +inf without turnover (and a positive mean); negative
    if the gross mean is already negative.
    """
    gross = portfolio_returns(returns_df, weights_df)
    charged = _charged_turnover(returns_df, weights_df)
    turnover = float(charged.loc[gross.index].mean())
    mean = float(gross.mean())
    if turnover == 0.0:
        return float("inf") if mean > 0 else float("nan")
    return mean / turnover


class SharpeTestResult(NamedTuple):
    sharpe_strategy: float  # Sharpe of the strategy being tested
    sharpe_benchmark: float  # Sharpe of the benchmark
    difference: float  # strategy - benchmark
    t_statistic: float  # GMM t-stat on the difference
    outperforms: bool  # strategy significantly better than benchmark
    underperforms: bool  # strategy significantly worse than benchmark
    p_approx: float  # approximate two-sided p-value (normal)


def _newey_west_cov(moments: np.ndarray, n_lags: int) -> np.ndarray:
    """Newey-West HAC covariance estimator for a (T, k) matrix of moment conditions.

    moments : (T, k) array — each row is the vector of moment conditions at time t
    n_lags  : number of lags to include (paper uses 22)

    Returns the (k, k) long-run covariance matrix S such that
    Avar(sqrt(T) * mean(moments)) = S.
    """
    T = moments.shape[0]
    m = moments - moments.mean(axis=0)
    S = (
        m.T @ m
    ) / T  # covariance matrix for the moment conditions, this is k * k.
    for lag in range(1, n_lags + 1):
        gamma = (
            m[lag:].T @ m[:-lag]
        ) / T  # the covariance of the moment conditions
        weight = 1.0 - lag / (n_lags + 1.0)  # Bartlett kernel
        S += weight * (gamma + gamma.T)
    return S


def sharpe_difference_test(
    returns_strategy: pd.Series,
    returns_benchmark: pd.Series,
    n_lags: int = 22,
    confidence: float = 0.95,
) -> SharpeTestResult:
    """Test whether a strategy's Sharpe ratio significantly differs from a benchmark.

    Implements the GMM approach from Anderson & Cheng (2016) Appendix B.1.
    The four moment conditions are:

        g1 = R_p   - s * sigma
        g2 = g1^2  - sigma^2
        g3 = R*_p  - (s - d) * sigma*
        g4 = g3^2  - sigma*^2

    where s  = Sharpe of strategy, d = difference (strategy - benchmark),
    sigma / sigma* are the respective standard deviations.

    Standard errors use a Newey-West HAC covariance with `n_lags` lags.
    The two series are matched on their common index labels.

    Parameters
    ----------
    returns_strategy  : excess portfolio return series for the strategy under test
    returns_benchmark : excess portfolio return series for the benchmark (e.g. robust BA)
    n_lags            : lags for Newey-West (paper uses 22)
    confidence        : confidence level for the significance flag (default 0.95)

    Returns
    -------
    SharpeTestResult namedtuple
    """
    idx = returns_strategy.index.intersection(returns_benchmark.index)
    r_s = returns_strategy.loc[idx].to_numpy(dtype=float)
    r_b = returns_benchmark.loc[idx].to_numpy(dtype=float)

    T = len(r_s)
    if T < max(n_lags + 2, 10):
        raise ValueError(
            f"Too few observations ({T}) for Newey-West with {n_lags} lags."
        )

    # GMM point estimates (exactly identified, closed form)
    sigma_s = float(np.std(r_s, ddof=1))
    sigma_b = float(np.std(r_b, ddof=1))
    s_hat = float(np.mean(r_s)) / sigma_s  # Sharpe of strategy
    sb_hat = float(np.mean(r_b)) / sigma_b  # Sharpe of benchmark
    d_hat = s_hat - sb_hat

    # (T, 4) moment conditions at the estimates
    g1: np.ndarray = r_s - s_hat * sigma_s
    g2: np.ndarray = g1**2 - sigma_s**2
    g3: np.ndarray = r_b - sb_hat * sigma_b
    g4: np.ndarray = g3**2 - sigma_b**2
    S = _newey_west_cov(np.column_stack([g1, g2, g3, g4]), n_lags)

    # Delta method.
    # the d is not linear in the means and covariances. using the taylor expansion of d
    # Linearising the four conditions and solving for d gives
    #   d_hat - d ≈ ḡ1/σ - s·ḡ2/(2σ²) - ḡ3/σ* + s*·ḡ4/(2σ*²) = Jd * g.,  s* = s - d
    # so Var(√T·d_hat) = J_d S J_d' with J_d the coefficients below. S is the covariance of the four moment conditions, estimated with Newey-West.
    J_d = np.array(
        [
            1.0 / sigma_s,
            -s_hat / (2.0 * sigma_s**2),
            -1.0 / sigma_b,
            sb_hat / (2.0 * sigma_b**2),
        ]
    )  # jocobian of d_hat w.r.t. the means and variances of the two return series.
    avar_d = float(J_d @ S @ J_d)
    se_d = np.sqrt(max(avar_d, 0.0) / T)

    if se_d > 0:
        t_stat = d_hat / se_d
    elif d_hat == 0:
        t_stat = 0.0  # identical series: no difference (p = 1)
    else:
        t_stat = np.sign(d_hat) * np.inf

    critical = norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    return SharpeTestResult(
        sharpe_strategy=s_hat,
        sharpe_benchmark=sb_hat,
        difference=d_hat,
        t_statistic=float(t_stat),
        outperforms=bool(t_stat > critical),
        underperforms=bool(t_stat < -critical),
        p_approx=float(2.0 * norm.sf(abs(t_stat))),
    )


class MeanDifferenceTestResult(NamedTuple):
    mean_a: float  # mean score of a over the compared periods
    mean_b: float  # mean score of b
    difference: float  # mean_a - mean_b
    t_statistic: float  # Newey-West t-stat on the difference
    a_higher: bool  # a's mean significantly higher
    b_higher: bool  # b's mean significantly higher
    p_approx: float  # approximate two-sided p-value (normal)
    n_obs: int  # periods compared


def mean_difference_test(
    series_a: pd.Series,
    series_b: pd.Series,
    n_lags: int = 22,
    confidence: float = 0.95,
) -> MeanDifferenceTestResult:
    """Test whether two strategies' mean per-period scores differ.

    Diebold & Mariano (1995): d_t = a_t - b_t on the periods where both are
    finite (matched by index label), t = mean(d) / sqrt(S / T) with S the
    Newey-West long-run variance of d (`n_lags` lags, Bartlett weights, as
    in sharpe_difference_test). Works for any per-period score, e.g. the
    daily log-likelihood or turnover. Whether a higher mean is better
    depends on the score; `a_higher` / `b_higher` only report the direction.
    """
    idx = series_a.index.intersection(series_b.index)
    a = series_a.loc[idx].to_numpy(dtype=float)
    b = series_b.loc[idx].to_numpy(dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    a, b = a[both], b[both]
    d = a - b

    T = len(d)
    if T < max(n_lags + 2, 10):
        raise ValueError(
            f"Too few observations ({T}) for Newey-West with {n_lags} lags."
        )

    d_hat = float(d.mean())
    long_run_var = float(_newey_west_cov(d[:, None], n_lags)[0, 0])
    se_d = np.sqrt(max(long_run_var, 0.0) / T)
    if se_d > 0:
        t_stat = d_hat / se_d
    elif d_hat == 0:
        t_stat = 0.0  # identical series: no difference (p = 1)
    else:
        t_stat = np.sign(d_hat) * np.inf

    critical = norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    return MeanDifferenceTestResult(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        difference=d_hat,
        t_statistic=float(t_stat),
        a_higher=bool(t_stat > critical),
        b_higher=bool(t_stat < -critical),
        p_approx=float(2.0 * norm.sf(abs(t_stat))),
        n_obs=T,
    )


def compare_to_benchmark(
    returns_df: pd.DataFrame,
    weights_benchmark: pd.DataFrame,
    weights_strategies: dict[str, pd.DataFrame],
    n_lags: int = 22,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compare multiple strategies against a single benchmark using the Sharpe GMM test.

    Parameters
    ----------
    returns_df          : asset excess return DataFrame
    weights_benchmark   : weights of the benchmark strategy (e.g. robust BA)
    weights_strategies  : dict of {name: weights_df} for each strategy to test
    n_lags              : Newey-West lags (paper uses 22)
    confidence          : significance threshold

    Returns
    -------
    DataFrame indexed by strategy name, one column per ``SharpeTestResult``
    field (sharpe_strategy, sharpe_benchmark, difference, t_statistic,
    outperforms, underperforms, p_approx).
    """
    r_bench = portfolio_returns(returns_df, weights_benchmark)
    rows = {
        name: sharpe_difference_test(
            portfolio_returns(returns_df, w),
            r_bench,
            n_lags=n_lags,
            confidence=confidence,
        )._asdict()
        for name, w in weights_strategies.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")
