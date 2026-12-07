import pytest

from pricer.black_scholes import bs_price
from pricer.monte_carlo import (
    mc_asian_price,
    mc_barrier_price,
    mc_convergence,
    mc_european_price,
)


S, K, T, r, sigma = 100, 100, 1, 0.05, 0.20
SEED = 42


def test_mc_call_converges_to_bs():
    res = mc_european_price(S, K, T, r, sigma, n_paths=100_000, seed=SEED, option="call")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert abs(res.price - bs) <= 3 * res.std_error
    assert res.price == pytest.approx(bs, rel=0.01)


def test_mc_put_converges_to_bs():
    res = mc_european_price(S, K, T, r, sigma, n_paths=100_000, seed=SEED, option="put")
    bs = bs_price(S, K, T, r, sigma, option="put")
    assert abs(res.price - bs) <= 3 * res.std_error
    assert res.price == pytest.approx(bs, rel=0.01)


def test_variance_reduction_lowers_std_error():
    res = mc_european_price(S, K, T, r, sigma, n_paths=100_000, seed=SEED, option="call")
    assert res.std_error < res.raw_std_error


def test_raw_estimate_also_close_to_bs():
    res = mc_european_price(S, K, T, r, sigma, n_paths=100_000, seed=SEED, option="call")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert abs(res.raw_price - bs) <= 3 * res.raw_std_error


def test_asian_call_below_european_call():
    asian = mc_asian_price(S, K, T, r, sigma, n_paths=50_000, n_steps=100, seed=SEED, option="call")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert 0.0 < asian.price < bs


def test_asian_variance_reduction_lowers_std_error():
    asian = mc_asian_price(S, K, T, r, sigma, n_paths=50_000, n_steps=100, seed=SEED, option="call")
    assert asian.std_error < asian.raw_std_error


def test_down_and_out_call_below_european_call():
    do = mc_barrier_price(S, K, T, r, sigma, barrier=90, n_paths=50_000, n_steps=100, seed=SEED, option="call")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert 0.0 < do.price < bs


def test_down_and_out_approaches_european_as_barrier_falls():
    bs = bs_price(S, K, T, r, sigma, option="call")
    near = mc_barrier_price(S, K, T, r, sigma, barrier=90, n_paths=50_000, n_steps=100, seed=SEED, option="call")
    far = mc_barrier_price(S, K, T, r, sigma, barrier=1, n_paths=50_000, n_steps=100, seed=SEED, option="call")
    assert far.price > near.price
    assert far.price == pytest.approx(bs, abs=0.25)


def test_knock_in_plus_knock_out_equals_european():
    do = mc_barrier_price(S, K, T, r, sigma, barrier=90, n_paths=50_000, n_steps=100, seed=SEED, option="call", barrier_type="down-and-out")
    di = mc_barrier_price(S, K, T, r, sigma, barrier=90, n_paths=50_000, n_steps=100, seed=SEED, option="call", barrier_type="down-and-in")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert do.price + di.price == pytest.approx(bs, abs=0.25)


def test_convergence_helper():
    results = mc_convergence(S, K, T, r, sigma, path_counts=(1_000, 10_000, 100_000), seed=SEED, option="call")
    bs = bs_price(S, K, T, r, sigma, option="call")
    assert [res.n_paths for res in results] == [1_000, 10_000, 100_000]
    assert results[-1].price == pytest.approx(bs, rel=0.01)
    assert results[-1].std_error < results[0].std_error


def test_mc_expired_option():
    res = mc_european_price(110, 100, 0, 0.05, 0.20, seed=SEED, option="call")
    assert res.price == 10.0
    assert res.std_error == 0.0


def test_invalid_option_type():
    with pytest.raises(ValueError):
        mc_european_price(S, K, T, r, sigma, option="banana")


def test_invalid_barrier_type():
    with pytest.raises(ValueError):
        mc_barrier_price(S, K, T, r, sigma, barrier=90, barrier_type="sideways")
