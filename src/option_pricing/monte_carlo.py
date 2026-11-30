import numpy as np

def monte_carlo_price(S, K, T, r, sigma, n_paths, option_type = "call", seed = None, antithetic = False):
    """Compute the Monte Carlo price of a European option (no dividends).

    Args:
        S: spot price
        K: strike price
        T: time to maturity, in years
        r: risk-free interest rate, as a decimal
        sigma: volatility, as a decimal
        n_paths: the number of simulated paths. If antithetic is True,
            Z and -Z are counted as two separate paths.
        option_type: 'call' or 'put'
        seed: seed for the random number generator. If None (default),
            the random numbers differ on each call. Pass an integer
            (e.g. 42) to reproduce the results.
        antithetic: if True, use antithetic variates (Z and -Z in pairs).

    Returns:
        tuple[float, float]: (price, std_error)
            price: Monte Carlo estimate of the option price,
                i.e. the mean of the discounted payoffs.
            std_error: Standard error of the estimate, i.e. the sample
                standard deviation (ddof = 1) of the discounted payoffs
                divided by sqrt(n_paths). If antithetic is True, it is computed
                from the n_paths / 2 pair averages instead.

    Raises:
        ValueError: If any of S, K, T or sigma is less than or equal to 0 or not finite.
        ValueError: If n_paths is not an int.
        ValueError: If n_paths is an integer less than 2.
        ValueError: If antithetic is True and n_paths is not an even integer greater than or equal to 4.
        ValueError: If option_type is neither 'call' nor 'put'.

    """

    params = [("S", S), ("K", K), ("T", T), ("sigma", sigma)]
    for name, value in params:
        if value <= 0 or not np.isfinite(value):
            raise ValueError(f"{name} must be positive and finite, got {value}")
    if not isinstance(n_paths, (int, np.integer)):
        raise ValueError(f"n_paths must be an int, got {n_paths} ({type(n_paths).__name__})")
    if not antithetic:
        if n_paths < 2:
            raise ValueError(f"n_paths must be an integer greater than or equal to 2, got {n_paths}")
    else:
        if n_paths < 4 or n_paths % 2 == 1:
            raise ValueError(f"n_paths must be an even integer greater than or equal to 4 when antithetic is True, got {n_paths}")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    rng = np.random.default_rng(seed)
    if not antithetic:
        z = rng.standard_normal(n_paths)
    else:
        n_pairs = int(n_paths / 2)
        z = rng.standard_normal(n_pairs)
        z = np.concatenate([z, -z])

    S_T = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0)
    else:
        payoffs = np.maximum(K - S_T, 0)

    discounted_payoffs = np.exp(-r * T) * payoffs
    price = np.mean(discounted_payoffs)
    if not antithetic:
        std_error = np.std(discounted_payoffs, ddof=1) / np.sqrt(n_paths)
    else:
        pair_averages = 0.5 * (discounted_payoffs[:n_pairs] + discounted_payoffs[n_pairs:])
        std_error = np.std(pair_averages, ddof=1) / np.sqrt(n_pairs)

    return price, std_error


if __name__ == "__main__":

    # 1. Price vs Black-Scholes: the BS price should lie within 2 standard errors
    #    of the Monte Carlo estimate (call and put)
    call_price, call_se = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 100000, option_type = "call", seed = 42, antithetic = False)
    print(call_price, call_se)
    assert abs(call_price - 10.4506) <= 2 * call_se, f"call_price should be within 2 standard errors of the BS price 10.4506, got {call_price} (2 * std_error = {2 * call_se})"

    put_price, put_se = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 100000, option_type = "put", seed = 42, antithetic = False)
    print(put_price, put_se)
    assert abs(put_price - 5.5735) <= 2 * put_se, f"put_price should be within 2 standard errors of the BS price 5.5735, got {put_price} (2 * std_error = {2 * put_se})"

    # 2. Standard error scaling: 100 times more paths should shrink
    #    the standard error to about 1/10
    _, call_1000_se = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = 42, antithetic = False)
    se_ratio = call_se / call_1000_se
    print(se_ratio)
    assert 0.088 <= se_ratio <= 0.112, f"se_ratio should be between 0.088 and 0.112 when n_paths is 100 times larger, got {se_ratio} (std_error: {call_1000_se} for 1000 paths, {call_se} for 100000 paths)"

    # 3. Seed: the same seed should give the same result,
    #    and a different seed should give a different result.
    price_seed_42_a, _ = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = 42, antithetic = False)
    price_seed_42_b, _ = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = 42, antithetic = False)
    price_seed_7, _ = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = 7, antithetic = False)
    assert price_seed_42_a == price_seed_42_b, f"price_seed_42_a should equal price_seed_42_b for the same seed, got {price_seed_42_a} vs {price_seed_42_b}"
    assert price_seed_42_a != price_seed_7, f"price_seed_42_a should differ from price_seed_7, got {price_seed_42_a} vs {price_seed_7}"

    # 4. Put-call parity: call - put should be close to S - K * exp(-r * T) = 4.8771
    difference = call_price - put_price
    tolerance = 2 * (call_se + put_se)
    print(difference)
    assert abs(difference - 4.8771) <= tolerance, f"call_price - put_price should be within 2 * (call_se + put_se) = {tolerance} of the parity value 4.8771 (S - K * exp(-r * T)), got {difference}"

    # 5. Antithetic variates: with the same n_paths, the BS price should lie
    #    within 2 standard errors, and the standard error should be clearly
    #    smaller than without antithetic (expected ratio: sqrt(1 + rho), about 0.71)
    call_anti_price, call_anti_se = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 100000, option_type = "call", seed = 42, antithetic = True)
    print(call_anti_price, call_anti_se)
    assert abs(call_anti_price - 10.4506) <= 2 * call_anti_se, f"call_anti_price should be within 2 standard errors of the BS price 10.4506 when antithetic is True, got {call_anti_price} (2 * std_error = {2 * call_anti_se})"

    put_anti_price, put_anti_se = monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 100000, option_type = "put", seed = 42, antithetic = True)
    print(put_anti_price, put_anti_se)
    assert abs(put_anti_price - 5.5735) <= 2 * put_anti_se, f"put_anti_price should be within 2 standard errors of the BS price 5.5735 when antithetic is True, got {put_anti_price} (2 * std_error = {2 * put_anti_se})"

    anti_se_ratio = call_anti_se / call_se
    print(anti_se_ratio)
    assert 0.6 <= anti_se_ratio <= 0.85, f"anti_se_ratio should be between 0.6 and 0.85 (expected about 0.71 = sqrt(1 + rho)), got {anti_se_ratio} (std_error: {call_anti_se} with antithetic, {call_se} without)"

    # 6. Input validation: invalid inputs should raise ValueError
    try:
        monte_carlo_price(S = -1, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = None, antithetic = False)
        assert False, "S = -1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = -1, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = None, antithetic = False)
        assert False, "K = -1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = -1, r = 0.05, sigma = 0.2, n_paths = 1000, option_type = "call", seed = None, antithetic = False)
        assert False, "T = -1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = -1, n_paths = 1000, option_type = "call", seed = None, antithetic = False)
        assert False, "sigma = -1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1, option_type = "call", seed = None, antithetic = False)
        assert False, "n_paths = 1 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 1000.0, option_type = "call", seed = None, antithetic = False)
        assert False, "n_paths = 1000.0 should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 2, option_type = "call", seed = None, antithetic = True)
        assert False, "n_paths = 2 should raise ValueError when antithetic is True"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 5, option_type = "call", seed = None, antithetic = True)
        assert False, "n_paths = 5 should raise ValueError when antithetic is True"
    except ValueError as e:
        print("got ValueError", e)

    try:
        monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 100, option_type = "cal", seed = None)
        assert False, "option_type = 'cal' should raise ValueError"
    except ValueError as e:
        print("got ValueError", e)

    # 7. Boundary inputs: the smallest valid n_paths should not raise ValueError
    #    (2 without antithetic, 4 with antithetic)
    monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 2, option_type = "call", seed = None)
    monte_carlo_price(S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, n_paths = 4, option_type = "call", seed = None, antithetic = True)
    print("all tests passed")
