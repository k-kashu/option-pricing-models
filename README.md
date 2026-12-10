# Option Pricing Models

Python implementations of four option pricing tools — Black-Scholes, a CRR binomial tree (European and American), Monte Carlo with antithetic variates, and an implied volatility solver — written from scratch, tested against reference values, and compared with SPY option prices.

**Key results**

- The binomial tree and Monte Carlo prices converge to the Black-Scholes price at the expected rates: the tree error is close to 2 / n, and the Monte Carlo standard error falls as 1 / √N.
- On 103 SPY option quotes (expiration 2026-12-11), the three models priced with one volatility (the at-the-money implied volatility, 0.1922) have almost the same error against the market mid prices (MAE 0.5779 to 0.5810). The error comes from that single volatility, not from the pricing method: market implied volatility falls as the strike rises (volatility skew), so the models price puts below the market and calls above it.

## Results

### 1. Convergence to Black-Scholes

European call with S = K = 100, T = 1, r = 5%, σ = 20% (Black-Scholes price 10.4506). Notebook: [`notebooks/01_model_convergence.ipynb`](notebooks/01_model_convergence.ipynb).

![Binomial tree convergence](figures/binomial_convergence.png)

- When the number of steps n increases tenfold, the absolute error falls to about one tenth. Error × n approaches 2 (1.9995 at n = 1000).
- The CRR price is above the Black-Scholes price for odd n and below it for even n.

![Monte Carlo convergence](figures/monte_carlo_convergence.png)

- The standard error falls with slope −1/2 on log-log axes, with and without antithetic variates (standard error × √N ≈ 14.8 without, ≈ 10.5 with antithetic).
- With 100,000 paths (seed 42): 10.4205 (standard error 0.0468) without antithetic variates, 10.4673 (standard error 0.0331) with them.

### 2. SPY market data

SPY options expiring 2026-12-11, quotes from 2026-12-04. Notebook: [`notebooks/02_market_data_comparison.ipynb`](notebooks/02_market_data_comparison.ipynb).

| Model | MAE | RMSE | Mean error (model − market) |
|---|---|---|---|
| Black-Scholes | 0.5805 | 0.6741 | −0.1008 |
| Binomial tree (American) | 0.5779 | 0.6720 | −0.0974 |
| Monte Carlo | 0.5810 | 0.6749 | −0.0919 |

![Implied volatility by strike](figures/market_iv_skew.png)

- Market implied volatility falls as the strike rises: 0.1922 to 0.7527 for the puts, 0.1370 to 0.1894 for the calls. It is at or above the model volatility for every put and below it for every call.

![Model prices and pricing errors by strike](figures/market_price_errors.png)

- With one volatility, the models price the puts below the market (mean error −0.5085) and the calls above it (mean error 0.7266).
- The error is close to zero near the spot price, largest at K = 706 (−1.0170) and K = 743 (1.0429), and small far from the spot price, where vega is close to zero.
- The binomial and Monte Carlo prices differ from the Black-Scholes price by at most 0.0349 and 0.0203, much less than the differences from the market.

## Implementation

All code is in `src/option_pricing/`. Each module checks its inputs (raising `ValueError` for invalid values) and has its tests in its `if __name__ == "__main__":` block.

| Module | Function | Method | Tests |
|---|---|---|---|
| `black_scholes.py` | `bs_price(S, K, T, r, sigma, option_type)` | Closed-form price, no dividends | Reference values (call 10.4506, put 5.5735), put-call parity |
| `binomial_tree.py` | `crr_binomial_price(S, K, T, r, sigma, n_steps, option_type, american)` | CRR tree with backward induction; for American options, early exercise is checked at every node | Hand-computed one-step price, convergence to Black-Scholes, American call = European call, American put ≥ European put |
| `monte_carlo.py` | `monte_carlo_price(S, K, T, r, sigma, n_paths, option_type, seed, antithetic)` | Terminal prices under geometric Brownian motion; returns the price and its standard error; optional antithetic variates | Black-Scholes price within ±2 standard errors, lower standard error with antithetic variates, reproducibility with a seed |
| `implied_vol.py` | `implied_volatility(market_price, S, K, T, r, option_type, tol, max_iter)` | Bisection on σ between 0.001 and 5, after checking the no-arbitrage bounds of the price | Round trip σ → price → σ on six calls and puts |

## Data and inputs

- **Option quotes**: Yahoo Finance via `yfinance`, collected with [`scripts/fetch_spy_options.py`](scripts/fetch_spy_options.py) at 15:30 ET on 2026-12-04 (338 quotes for the 2026-12-11 expiration). The quotes are delayed by about 15 minutes, so they are treated as quotes at about 15:15 ET.
- **Spot price**: SPY 1-minute bars from Yahoo Finance (`Ticker("SPY").history(period="5d", interval="1m")`). S = 727.44, the close of the 15:14 ET bar.
- **Time to expiry**: from 15:15 ET on 2026-12-04 to 16:00 ET on 2026-12-11 (7 days and 45 minutes), T = 0.019264 years (365-day year).
- **Risk-free rate**: r = 0.0417, the 4-week Treasury bill rate (coupon equivalent) on 2026-12-04, from the U.S. Treasury Daily Treasury Bill Rates.
- **Dividends**: none. The next ex-dividend date (2026-12-18) is after the expiration.
- **Filters**: bid above zero, out-of-the-money side only (calls with K > S, puts with K < S), and mid price of at least 0.05 (quotes below this sit at the 0.01 tick floor). 103 quotes remain: 34 calls and 69 puts.
- **Checks**: for strikes 715 to 740, the call and put implied volatilities at the same strike differ by 0.0024 on average, which shows that the quotes are consistent with S = 727.44 within about 0.1 dollars.

The raw data files (`data/raw/`) are not included, because Yahoo Finance data is intended for personal use only.

## Limitations

- SPY options are American. Black-Scholes and Monte Carlo price European options; only the binomial tree includes early exercise.
- The comparison uses one expiration and one snapshot of delayed quotes, so the numbers describe this date only.
- One volatility is used for all strikes. The comparison shows the size and shape of the skew, not the accuracy of a model calibrated to it.
- Quotes with a mid price below 0.05 are excluded. Including them would make the Black-Scholes MAE look smaller (0.3737 instead of 0.5805), because their price errors are small in dollars.

## How to run

Requires Python 3.11 or later (pandas 3).

```bash
git clone https://github.com/k-kashu/option-pricing-models.git
cd option-pricing-models
conda create -n option-pricing python=3.11
conda activate option-pricing
pip install -r requirements.txt
pip install -e .
```

Run the tests of each module:

```bash
python src/option_pricing/black_scholes.py
python src/option_pricing/binomial_tree.py
python src/option_pricing/monte_carlo.py
python src/option_pricing/implied_vol.py
```

Notebooks:

- `notebooks/01_model_convergence.ipynb` runs as is.
- `notebooks/02_market_data_comparison.ipynb` needs the option chain and the 1-minute bar files in `data/raw/`. New data can be collected with `scripts/fetch_spy_options.py` during U.S. market hours, but it will give different numbers from those above.

## Repository structure

```text
option-pricing-models/
├── src/option_pricing/
│   ├── black_scholes.py
│   ├── binomial_tree.py
│   ├── monte_carlo.py
│   └── implied_vol.py
├── notebooks/
│   ├── 01_model_convergence.ipynb
│   └── 02_market_data_comparison.ipynb
├── scripts/
│   └── fetch_spy_options.py
├── figures/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## References

- John C. Hull, *Options, Futures, and Other Derivatives*.
- Paul Glasserman, *Monte Carlo Methods in Financial Engineering*.

## License

See [LICENSE](LICENSE).
