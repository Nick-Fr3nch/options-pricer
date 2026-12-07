"""
Monte Carlo pricer for European and path-dependent options.

Simulates geometric Brownian motion under the risk-neutral measure,

    dS = (r - q) * S * dt + sigma * S * dW,

and prices an option as the discounted mean payoff across paths:

    price = exp(-rT) * E[payoff]

Two variance-reduction techniques are applied on top of the raw estimator:

  - Antithetic variates: every normal draw Z is paired with -Z, and the
    pair's average payoff is a single sample. The two halves of a pair are
    negatively correlated, so the average is steadier than either half.
  - Control variate: a second payoff whose exact expectation is known is
    simulated on the same paths, and its sampling error is subtracted
    (scaled by the optimal beta) from the target payoff. For the exotics
    the control is the vanilla European payoff, anchored to its
    Black-Scholes price. For the European pricer itself the control is
    the asset-or-nothing payoff, whose Black-Scholes value is
    S * exp(-qT) * N(d1) for a call (N(-d1) for a put).

Every pricer returns an MCResult with the variance-reduced price and its
standard error, plus the raw (no variance reduction) estimate for
comparison.
"""

from dataclasses import dataclass
from math import exp, log, sqrt
from typing import List, Optional, Tuple

import numpy as np

from pricer.black_scholes import bs_price, norm_cdf


@dataclass
class MCResult:
    price: float
    std_error: float
    raw_price: float = 0.0
    raw_std_error: float = 0.0
    n_paths: int = 0


def _validate_option(option: str) -> str:
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    return option


def _paths_from_normals(
    S: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    z: np.ndarray,
) -> np.ndarray:
    """Build GBM price paths (shape n_paths x (n_steps + 1)) from normals."""
    n_paths, n_steps = z.shape
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma * sigma) * dt
    log_steps = drift + sigma * sqrt(dt) * z
    log_paths = np.cumsum(log_steps, axis=1)
    paths = S * np.exp(log_paths)
    start = np.full((n_paths, 1), float(S))
    return np.hstack([start, paths])


def _simulate_paths(
    S: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    z = rng.standard_normal((n_paths, n_steps))
    return _paths_from_normals(S, T, r, sigma, q, z)


def _vanilla_payoff(terminal: np.ndarray, K: float, option: str) -> np.ndarray:
    if option == "call":
        return np.maximum(terminal - K, 0.0)
    return np.maximum(K - terminal, 0.0)


def _estimate(
    payoffs: np.ndarray,
    control_payoffs: Optional[np.ndarray] = None,
    control_mean: Optional[float] = None,
) -> Tuple[float, float]:
    """Mean and standard error, with optional control-variate adjustment."""
    y = payoffs
    if control_payoffs is not None and control_mean is not None:
        var = float(np.var(control_payoffs, ddof=1))
        if var > 0.0:
            beta = float(np.cov(y, control_payoffs, ddof=1)[0, 1]) / var
            y = y - beta * (control_payoffs - control_mean)
    n = y.size
    return float(np.mean(y)), float(np.std(y, ddof=1) / sqrt(n))


def _run_mc(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    n_paths: int,
    n_steps: int,
    seed: Optional[int],
    antithetic: bool,
    control_variate: bool,
    payoff_fn,
    control_fn,
    control_mean: Optional[float],
) -> MCResult:
    """
    Shared engine: run the raw estimator, then the variance-reduced one.

    payoff_fn and control_fn map a path matrix to undiscounted payoffs.
    control_mean is the exact expectation of the *discounted* control.
    """
    disc = exp(-r * T)
    rng = np.random.default_rng(seed)

    # Raw estimator: plain Monte Carlo, no variance reduction.
    raw_paths = _simulate_paths(S, T, r, sigma, q, n_paths, n_steps, rng)
    raw_price, raw_se = _estimate(disc * payoff_fn(raw_paths))

    if not antithetic and not control_variate:
        return MCResult(raw_price, raw_se, raw_price, raw_se, n_paths)

    # Variance-reduced estimator.
    if antithetic:
        n_pairs = max(n_paths // 2, 1)
        z = rng.standard_normal((n_pairs, n_steps))
        plus = _paths_from_normals(S, T, r, sigma, q, z)
        minus = _paths_from_normals(S, T, r, sigma, q, -z)
        y = 0.5 * disc * (payoff_fn(plus) + payoff_fn(minus))
        x = None
        if control_variate:
            x = 0.5 * disc * (control_fn(plus) + control_fn(minus))
    else:
        paths = _simulate_paths(S, T, r, sigma, q, n_paths, n_steps, rng)
        y = disc * payoff_fn(paths)
        x = disc * control_fn(paths) if control_variate else None

    if not control_variate:
        x, control_mean = None, None
    price, se = _estimate(y, x, control_mean)
    return MCResult(price, se, raw_price, raw_se, n_paths)


def mc_european_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    n_paths: int = 100_000,
    seed: Optional[int] = None,
    option: str = "call",
    antithetic: bool = True,
    control_variate: bool = True,
) -> MCResult:
    """
    Price a European call or put by Monte Carlo.

    Parameters
    ----------
    S : spot price
    K : strike price
    T : time to expiry in years
    r : risk-free rate (continuous)
    sigma : volatility (annualized)
    q : dividend yield (continuous), default 0
    n_paths : number of simulated paths (total, before antithetic pairing)
    seed : seed for numpy's default_rng; None = nondeterministic
    option : "call" or "put"
    antithetic : pair each draw Z with -Z
    control_variate : adjust using the asset-or-nothing payoff, whose
        Black-Scholes value S * exp(-qT) * N(d1) (call) is known exactly
    """
    option = _validate_option(option)

    if T <= 0:
        intrinsic = float(max(S - K, 0.0) if option == "call" else max(K - S, 0.0))
        return MCResult(intrinsic, 0.0, intrinsic, 0.0, n_paths)

    def payoff_fn(paths: np.ndarray) -> np.ndarray:
        return _vanilla_payoff(paths[:, -1], K, option)

    def control_fn(paths: np.ndarray) -> np.ndarray:
        terminal = paths[:, -1]
        if option == "call":
            return terminal * (terminal > K)
        return terminal * (terminal < K)

    # Exact Black-Scholes value of the discounted asset-or-nothing payoff.
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    if option == "call":
        control_mean = S * exp(-q * T) * norm_cdf(d1)
    else:
        control_mean = S * exp(-q * T) * norm_cdf(-d1)

    return _run_mc(
        S, K, T, r, sigma, q, n_paths, 1, seed,
        antithetic, control_variate, payoff_fn, control_fn, control_mean,
    )


def mc_asian_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: Optional[int] = None,
    option: str = "call",
    antithetic: bool = True,
    control_variate: bool = True,
) -> MCResult:
    """
    Price an arithmetic-average Asian call or put by Monte Carlo.

    The payoff is based on the average of the simulated prices at the
    n_steps fixing times t_1..t_N (the spot at t=0 is not a fixing).
    The control variate is the vanilla European payoff on the same
    paths, anchored to its Black-Scholes price.
    """
    option = _validate_option(option)

    if T <= 0:
        intrinsic = float(max(S - K, 0.0) if option == "call" else max(K - S, 0.0))
        return MCResult(intrinsic, 0.0, intrinsic, 0.0, n_paths)

    def payoff_fn(paths: np.ndarray) -> np.ndarray:
        average = paths[:, 1:].mean(axis=1)
        return _vanilla_payoff(average, K, option)

    def control_fn(paths: np.ndarray) -> np.ndarray:
        return _vanilla_payoff(paths[:, -1], K, option)

    control_mean = bs_price(S, K, T, r, sigma, q=q, option=option)

    return _run_mc(
        S, K, T, r, sigma, q, n_paths, n_steps, seed,
        antithetic, control_variate, payoff_fn, control_fn, control_mean,
    )


def mc_barrier_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    barrier: float,
    q: float = 0.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: Optional[int] = None,
    option: str = "call",
    barrier_type: str = "down-and-out",
    antithetic: bool = True,
    control_variate: bool = True,
) -> MCResult:
    """
    Price a barrier call or put by Monte Carlo.

    Parameters
    ----------
    barrier : barrier level B
    barrier_type : "down-and-out", "up-and-out", "down-and-in", or
        "up-and-in". Knock-in payoffs are computed path by path
        (in + out = vanilla on every path, so no parity shortcut is
        needed). The barrier is monitored at the n_steps simulated
        times plus at inception, so monitoring is discrete: a
        continuously monitored knock-out would be worth slightly less.
    """
    option = _validate_option(option)
    barrier_type = barrier_type.lower()
    if barrier_type not in ("down-and-out", "up-and-out", "down-and-in", "up-and-in"):
        raise ValueError(
            "barrier_type must be 'down-and-out', 'up-and-out', "
            "'down-and-in', or 'up-and-in'"
        )

    down = barrier_type.startswith("down")
    knock_in = barrier_type.endswith("in")

    if T <= 0:
        intrinsic = float(max(S - K, 0.0) if option == "call" else max(K - S, 0.0))
        breached = (barrier >= S) if down else (barrier <= S)
        price = intrinsic if breached == knock_in else 0.0
        return MCResult(price, 0.0, price, 0.0, n_paths)

    def breached_fn(paths: np.ndarray) -> np.ndarray:
        if down:
            return paths.min(axis=1) <= barrier
        return paths.max(axis=1) >= barrier

    def payoff_fn(paths: np.ndarray) -> np.ndarray:
        vanilla = _vanilla_payoff(paths[:, -1], K, option)
        breached = breached_fn(paths)
        if knock_in:
            return vanilla * breached
        return vanilla * (~breached)

    def control_fn(paths: np.ndarray) -> np.ndarray:
        return _vanilla_payoff(paths[:, -1], K, option)

    control_mean = bs_price(S, K, T, r, sigma, q=q, option=option)

    return _run_mc(
        S, K, T, r, sigma, q, n_paths, n_steps, seed,
        antithetic, control_variate, payoff_fn, control_fn, control_mean,
    )


def mc_convergence(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    path_counts: Tuple[int, ...] = (1_000, 10_000, 100_000),
    seed: Optional[int] = None,
    option: str = "call",
) -> List[MCResult]:
    """
    European Monte Carlo estimates at increasing path counts.

    The same seed is used for every count, so the larger runs reuse the
    same underlying normal draws as the smaller ones and the estimates
    settle onto the Black-Scholes price instead of jumping around.
    """
    option = _validate_option(option)
    return [
        mc_european_price(
            S, K, T, r, sigma, q=q, n_paths=n, seed=seed, option=option
        )
        for n in path_counts
    ]
