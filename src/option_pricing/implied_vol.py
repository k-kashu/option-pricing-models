import numpy as np
from option_pricing.black_scholes import bs_price

SIGMA_LOWER = 0.001
SIGMA_UPPER = 5

def implied_volatility(market_price, S, K, T, r, option_type="call", tol=1e-8, max_iter=50):
    """Compute the implied volatility of a European option (no dividends).

    The volatility is found by bisection: the search interval for sigma
    is halved at each step until the model price is within tol of
    market_price.

    Args:
        market_price: Market price of the option per unit of the
            underlying (not per contract). Must be positive and finite,
            strictly within the no-arbitrage bounds, and between the model
            prices at sigma=0.001 and sigma=5 (the search range).
        S: spot price
        K: strike price
        T: time to maturity, in years
        r: risk-free interest rate, as a decimal
        option_type: 'call' or 'put'
        tol: Tolerance on the price, not on sigma. The search stops
            when the absolute difference between the model price and
            market_price is at most tol. Must be positive and finite.
            A larger tol gives a less accurate volatility; the choice is
            left to the caller. Defaults to 1e-8.
        max_iter: Maximum number of bisection steps.
            Must be an int >= 1. If the price is not within tol
            after max_iter steps, a RuntimeError is raised. Defaults to 50,
            which is enough for tol=1e-8 in typical cases.

    Returns:
        float: sigma (implied volatility, as a decimal)

    Raises:
        ValueError: If any of market_price, S, K, T or tol is less than or equal to 0 or not finite.
        ValueError: If option_type is neither 'call' nor 'put'.
        ValueError: If max_iter is not an int.
        ValueError: If max_iter is an integer less than 1.
        ValueError: If market_price is not strictly within the no-arbitrage bounds for the given option_type.
        ValueError: If market_price is below the model price at sigma=0.001 or above the model price at sigma=5,
            i.e. the implied volatility lies outside the search range.
        RuntimeError: If the price is not within tol after max_iter steps.

    """
    params = [("market_price", market_price), ("S", S), ("K", K), ("T", T), ("tol", tol)]
    for name, value in params:
        if value <= 0 or not np.isfinite(value):
            raise ValueError(f"{name} must be positive and finite, got {value}")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if not isinstance(max_iter, (int, np.integer)):
        raise ValueError(f"max_iter must be an int, got {max_iter} ({type(max_iter).__name__})")
    if max_iter < 1:
        raise ValueError(f"max_iter must be an integer greater than or equal to 1, got {max_iter}")

    if option_type == "call":
        no_arb_lower = max(S - K * np.exp(-r * T), 0)
        no_arb_upper = S
    else:
        no_arb_lower = max(K * np.exp(-r * T) - S, 0)
        no_arb_upper = K * np.exp(-r * T)

    if not no_arb_lower < market_price < no_arb_upper:
        raise ValueError(f"market_price must be strictly between the no-arbitrage bounds {no_arb_lower} and {no_arb_upper} for a {option_type}, got {market_price}")

    search_price_lower = bs_price(S=S, K=K, T=T, r=r, sigma=SIGMA_LOWER, option_type=option_type)
    search_price_upper = bs_price(S=S, K=K, T=T, r=r, sigma=SIGMA_UPPER, option_type=option_type)
    if not search_price_lower <= market_price <= search_price_upper:
        raise ValueError(f"market_price must be between {search_price_lower} and {search_price_upper} (inclusive), the {option_type} prices at sigma={SIGMA_LOWER} and sigma={SIGMA_UPPER}, got {market_price}; the implied volatility is outside the search range")

    sigma_low = SIGMA_LOWER
    sigma_high = SIGMA_UPPER

    for _ in range(max_iter):
        sigma_mid = 0.5 * (sigma_low + sigma_high)
        model_price = bs_price(S=S, K=K, T=T, r=r, sigma=sigma_mid, option_type=option_type)
        if abs(market_price - model_price) <= tol:
            return sigma_mid
        if model_price > market_price:
            sigma_high = sigma_mid
        else:
            sigma_low = sigma_mid

    raise RuntimeError(f"bisection did not converge within max_iter={max_iter} steps: sigma is between {sigma_low} and {sigma_high}, and the last price difference is {abs(model_price - market_price)} (tol={tol}); try a larger max_iter or tol")


if __name__ == "__main__":

    # Input validation: invalid inputs should raise ValueError
    try:
        implied_volatility(market_price=0, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=-1, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=-1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=np.nan, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=np.nan should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=np.inf, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "S=np.inf should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=-100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "K=-100 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=0, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "T=0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=0, max_iter=50)
        assert False, "tol=0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=-1e-8, max_iter=50)
        assert False, "tol=-1e-8 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="Call", tol=1e-8, max_iter=50)
        assert False, "option_type='Call' should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=2.5)
        assert False, "max_iter=2.5 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50.0)
        assert False, "max_iter=50.0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=0)
        assert False, "max_iter=0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=-1)
        assert False, "max_iter=-1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    # Valid inputs: these calls should not raise
    implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=np.int64(50))
    implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=-0.01, option_type="call", tol=1e-8, max_iter=50)
    implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)

    # Price range: prices outside the no-arbitrage bounds or the search range should raise ValueError
    try:
        implied_volatility(market_price=100, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=100 should raise ValueError"
    except ValueError as e:
        assert "no-arbitrage" in str(e), f"market_price=100 (call) should fail the no-arbitrage check, got: {e}"

    try:
        implied_volatility(market_price=100 - 100 * np.exp(-0.05), S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=100 - 100 * np.exp(-0.05) should raise ValueError"
    except ValueError as e:
        assert "no-arbitrage" in str(e), f"market_price=100 - 100 * np.exp(-0.05) (call) should fail the no-arbitrage check, got: {e}"

    try:
        implied_volatility(market_price=96, S=100, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)
        assert False, "market_price=96 should raise ValueError"
    except ValueError as e:
        assert "no-arbitrage" in str(e), f"market_price=96 (put) should fail the no-arbitrage check, got: {e}"

    try:
        implied_volatility(market_price=15, S=80, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)
        assert False, "market_price=15 should raise ValueError"
    except ValueError as e:
        assert "no-arbitrage" in str(e), f"market_price=15 (put) should fail the no-arbitrage check, got: {e}"

    try:
        implied_volatility(market_price=99, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
        assert False, "market_price=99 should raise ValueError"
    except ValueError as e:
        assert "search range" in str(e), f"market_price=99 (call) should fail the search range check, got: {e}"

    try:
        implied_volatility(market_price=94.5, S=100, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)
        assert False, "market_price=94.5 (put) should raise ValueError"
    except ValueError as e:
        assert "search range" in str(e), f"market_price=94.5 (put) should fail the search range check, got: {e}"

    # Price range: these prices are valid and should not raise
    implied_volatility(market_price=bs_price(S=100, K=100, T=1, r=0.05, sigma=5), S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
    implied_volatility(market_price=5.5735, S=100, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)

    # Bisection: the returned sigma should reproduce the market price
    sigma_call = implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=50)
    assert abs(sigma_call - 0.2) < 1e-6, f"implied volatility for call 10.4506 should be within 1e-6 of 0.2, got {sigma_call}"

    sigma_put = implied_volatility(market_price=5.5735, S=100, K=100, T=1, r=0.05, option_type="put", tol=1e-8, max_iter=50)
    assert abs(sigma_put - 0.2) < 1e-6, f"implied volatility for put 5.5735 should be within 1e-6 of 0.2, got {sigma_put}"

    call_repriced = bs_price(S=100, K=100, T=1, r=0.05, sigma=sigma_call)
    assert abs(call_repriced - 10.4506) <= 1e-8, f"bs_price at sigma={sigma_call} should be within tol=1e-8 of 10.4506, got {call_repriced}"

    # Max iterations: not converging within max_iter steps should raise RuntimeError
    try:
        implied_volatility(market_price=10.4506, S=100, K=100, T=1, r=0.05, option_type="call", tol=1e-8, max_iter=1)
        assert False, "max_iter=1 should raise RuntimeError"
    except RuntimeError as e:
        print("got RuntimeError", e)

    # Round trip: sigma -> price -> sigma should return the original sigma
    # each case: (option_type, K, T, sigma), with S=100 and r=0.05 fixed
    round_trip_cases = [
        ("call", 100, 1, 0.20),
        ("call", 90, 1, 0.15),
        ("call", 110, 1, 0.35),
        ("put", 100, 0.5, 0.25),
        ("put", 120, 0.25, 0.30),
        ("put", 80, 2, 0.40),
    ]

    for option_type, K, T, sigma in round_trip_cases:
        exact_price = bs_price(S=100, K=K, T=T, r=0.05, sigma=sigma, option_type=option_type)
        sigma_back = implied_volatility(market_price=exact_price, S=100, K=K, T=T, r=0.05, option_type=option_type, tol=1e-8, max_iter=50)
        assert abs(sigma_back - sigma) < 1e-6, f"round trip for {option_type} K={K} T={T}: sigma_back should be within 1e-6 of {sigma}, got {sigma_back}"

    print("all tests passed")