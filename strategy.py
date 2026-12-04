"""Calculation functions shared by the Streamlit app and the notebook.

The notebook defines these SAME functions inline (so it runs on its own in Colab).
tests/test_consistency.py checks that both versions are identical and give identical results.

Conventions (see class_materials_index.md):
- Prices: Yahoo Finance adjusted closes (auto_adjust=True: dividends and splits included).
- Portfolios are built from daily SIMPLE returns (exact aggregation across assets).
- Performance measures use monthly LOG returns (course convention), annualized x12 (mean) and x sqrt(12) (volatility).
- Beta is NOT annualized.
"""
import math

import numpy as np
import pandas as pd


def download_prices(tickers, start, end, attempts=3):
    """Daily adjusted close prices from Yahoo Finance (yfinance, auto_adjust=True).

    `end` is inclusive here (yfinance's own `end` is exclusive, so we add one day).
    Yahoo sometimes rate-limits a fresh Colab session, so a failed download is retried
    (after 10 s, then 20 s) before giving up with a clear message.
    Fails loudly if a ticker is missing or the history is too short.
    """
    import time
    import yfinance as yf
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for attempt in range(1, attempts + 1):
        try:
            data = yf.download(tickers, start=start, end=end_exclusive, interval="1d",
                               auto_adjust=True, progress=False)
            prices = data["Close"][tickers]                   # keep the ticker order we asked for
            for t in tickers:                                 # check every ticker has data
                if prices[t].dropna().empty:
                    raise ValueError(f"no data for {t}")
            break
        except Exception as e:                                # yfinance signals failures in several ways
            if attempt == attempts:
                raise RuntimeError(f"Yahoo Finance download failed {attempts} times ({e}). "
                                   "Wait a minute and run this cell again.") from e
            time.sleep(10 * attempt)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    if prices.index[0] > pd.Timestamp(start) + pd.Timedelta(days=10):
        raise ValueError(f"Data starts on {prices.index[0].date()}, later than the requested {start}.")
    return prices


def download_rf(series, start, end):
    """Monthly risk-free rate from FRED (keyless CSV, as in Lecture 3).

    Returns the monthly LOG risk-free return, ln(1 + rate/100)/12, indexed by month (Period 'M').
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    raw = pd.read_csv(url, index_col=0, parse_dates=True)
    rate = pd.to_numeric(raw.iloc[:, 0], errors="coerce")        # % per year; '.' = missing -> NaN
    rate = rate.loc[start:end].dropna()
    rate.index = rate.index.to_period("M")
    return np.log(1 + rate / 100) / 12


def download_ecb(series_key, start, end):
    """One series from the European Central Bank's Data Portal API (keyless CSV), indexed by date.

    Used for the EUR/USD reference rate ('EXR/D.USD.EUR.SP00.A': US dollars per 1 euro, daily) and
    3-month Euribor ('FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA': monthly average, % per year).
    """
    import time
    url = (f"https://data-api.ecb.europa.eu/service/data/{series_key}"
           f"?format=csvdata&startPeriod={start}&endPeriod={end}")
    for attempt in range(1, 5):                        # the ECB API sometimes answers 503 (busy): retry
        try:
            raw = pd.read_csv(url, usecols=["TIME_PERIOD", "OBS_VALUE"])
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * attempt)
    values = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")    # holidays have no value -> NaN
    series = pd.Series(values.values, index=pd.to_datetime(raw["TIME_PERIOD"])).dropna().sort_index()
    if series.empty:
        raise ValueError(f"No data downloaded from the ECB for {series_key}.")
    return series


def euribor_monthly(euribor_pct):
    """3-month Euribor (% per year, one value per month) -> monthly LOG rate ln(1 + rate/100)/12 by month.

    The same conversion as download_rf, so euro and dollar excess returns are measured the same way.
    """
    rate = euribor_pct.copy()
    rate.index = rate.index.to_period("M")
    return np.log(1 + rate / 100) / 12


def rebalance_dates(daily_returns, freq):
    """Last trading day of each month ('M') or of each quarter ('Q') in the return data."""
    dates = daily_returns.index.to_series()
    return pd.DatetimeIndex(dates.groupby(dates.index.to_period(freq)).last().values)


def inverse_vol_weights(daily_returns, rebalance_dates, lookback_days):
    """Inverse-volatility weights at each rebalance date.

    For each date t in rebalance_dates: sigma_i = std of asset i's daily returns over the
    trailing lookback_days up to and including t, annualized by sqrt(252);
    w_i = (1/sigma_i) / sum_j (1/sigma_j).
    Dates without a full lookback window are skipped.
    Returns a DataFrame (index = rebalance dates, columns = assets). Weights decided at t are
    applied ONLY from the first trading day after t (see backtest).
    """
    rows = {}
    for t in rebalance_dates:
        window = daily_returns.loc[:t].tail(lookback_days)    # only data up to and including t
        if len(window) < lookback_days or window.isna().any().any():
            continue                                          # not enough history yet
        sigma = window.std() * np.sqrt(252)                   # annualized volatility of each asset
        inv = 1 / sigma
        rows[t] = inv / inv.sum()                             # weights sum to 1
    return pd.DataFrame(rows).T


def fixed_weights(rebalance_dates, weights):
    """Benchmark target weights: the same weights (a dict ticker -> weight) at every rebalance date."""
    return pd.DataFrame([weights] * len(rebalance_dates), index=rebalance_dates)


def backtest(daily_returns, target_weights, cost_bps):
    """Run the portfolio through time with rebalancing to target_weights and proportional costs.

    - Starts in cash at the first rebalance date t0 and buys the target weights (this first trade pays costs too).
    - Weights decided at the close of rebalance date t earn returns from the first trading day after t.
    - Between rebalances the holdings drift with prices (buy-and-hold inside the period).
    - Cost at each rebalance = cost_bps/10,000 x sum_i |target_i - drifted_i| (every unit bought or sold pays).
    Returns a DataFrame of MONTHLY simple returns (index = month-end trading days) with columns:
    gross (before costs), net (after costs) and turnover (sum |delta w| traded in that month).
    """
    c = cost_bps / 10_000
    assets = target_weights.columns
    rets = daily_returns[assets]
    dates = list(target_weights.index)
    held = pd.Series(0.0, index=assets)        # weights held just before trading (start in cash)
    gross_value, net_value = 1.0, 1.0
    gross_path, net_path, trades = {}, {}, {}
    for k, t in enumerate(dates):
        end = dates[k + 1] if k + 1 < len(dates) else rets.index[-1]
        period = rets.loc[(rets.index > t) & (rets.index <= end)]   # returns AFTER the decision date
        if period.empty:
            continue                                   # last decision date: nothing left to invest in
        target = target_weights.loc[t]
        turnover = (target - held).abs().sum()
        trades[period.index[0]] = turnover             # booked in the month whose return pays the cost
        net_value *= 1 - c * turnover                  # pay costs when trading at t
        growth = (1 + period).cumprod()                # growth of $1 in each asset since t
        port_growth = (growth * target).sum(axis=1)    # growth of the portfolio since t
        for d, g in port_growth.items():
            gross_path[d] = gross_value * g
            net_path[d] = net_value * g
        gross_value *= port_growth.iloc[-1]
        net_value *= port_growth.iloc[-1]
        held = target * growth.iloc[-1] / port_growth.iloc[-1]    # drifted weights at the next rebalance
    daily = pd.DataFrame({"gross": pd.Series(gross_path), "net": pd.Series(net_path)}).sort_index()
    month_end = daily.groupby(daily.index.to_period("M")).tail(1)   # value at each month-end
    monthly = month_end.pct_change()
    monthly.iloc[0] = month_end.iloc[0] - 1.0          # first month: relative to the starting value of 1
    trades = pd.Series(trades)
    turnover = trades.groupby(trades.index.to_period("M")).sum()
    monthly["turnover"] = turnover.reindex(monthly.index.to_period("M")).fillna(0.0).values
    return monthly


def cumulative_index(monthly_returns, start_date):
    """Growth of 1 invested at start_date: 1 on start_date, then the running product of (1 + monthly return).

    monthly_returns: DataFrame of monthly simple returns (one column per portfolio).
    """
    growth = (1 + monthly_returns).cumprod()
    start = pd.DataFrame(1.0, index=[pd.Timestamp(start_date)], columns=monthly_returns.columns)
    return pd.concat([start, growth])


def yearly_returns(monthly_returns):
    """Compounded calendar-year returns from monthly simple returns (a partial last year is year-to-date)."""
    return (1 + monthly_returns).groupby(monthly_returns.index.year).prod() - 1


def max_drawdown(cumulative):
    """Maximum drawdown of a cumulative index: max_t (HWM_t - P_t) / HWM_t (course formula sheet)."""
    hwm = cumulative.cummax()                          # high-water mark
    return ((hwm - cumulative) / hwm).max()


def drawdown_episodes(cumulative, n=5):
    """The n deepest drawdown episodes of a cumulative index (e.g. month-end values starting at 1).

    An episode starts at a peak (a new high-water mark), reaches its trough, and ends on the first date the
    index is back at or above that peak (recovery = NaT if it has not recovered by the end of the sample).
    Returns a DataFrame sorted from deepest: peak, trough, recovery, depth = (peak - trough) / peak.
    """
    drawdown = 1 - cumulative / cumulative.cummax()
    episodes, peak, trough, depth = [], cumulative.index[0], None, 0.0
    for date, d in drawdown.items():
        if d == 0:                                     # at a high-water mark: close any open episode
            if depth > 0:
                episodes.append((peak, trough, date, depth))
            peak, trough, depth = date, None, 0.0
        elif d > depth:                                # a new low within the current episode
            trough, depth = date, d
    if depth > 0:                                      # still below the peak at the end of the sample
        episodes.append((peak, trough, pd.NaT, depth))
    table = pd.DataFrame(episodes, columns=["peak", "trough", "recovery", "depth"])
    return table.sort_values("depth", ascending=False).head(n).reset_index(drop=True)


def risk_contributions(daily_returns, target_weights, lookback_days):
    """Each asset's share of total portfolio risk at each rebalance date (ex ante).

    Uses the covariance matrix S of daily returns over the same trailing window as the volatility estimate
    (data up to and including t). Risk contribution of asset i: RC_i = w_i x (S w)_i / (w' S w); they sum to 1.
    Equal contributions would be full risk parity; inverse volatility only equalizes them when the
    correlations are all equal, so this shows how close the rule gets.
    """
    assets = target_weights.columns
    rows = {}
    for t, w in target_weights.iterrows():
        window = daily_returns[assets].loc[:t].tail(lookback_days)
        if len(window) < lookback_days or window.isna().any().any():
            continue                                   # not enough (complete) history yet
        cov = window.cov().values                      # annualizing would cancel in the ratio
        marginal = cov @ w.values                      # (S w)_i: how much asset i adds to risk at the margin
        rows[t] = pd.Series(w.values * marginal / (w.values @ marginal), index=assets)
    return pd.DataFrame(rows).T


def eur_unhedged(usd_returns, usd_per_eur):
    """Monthly returns of a dollar portfolio for a euro investor who does NOT hedge the currency.

    usd_returns: monthly simple returns in USD (T months). usd_per_eur: EUR/USD rate (USD per 1 euro) at the
    start date and at each of the T month-ends (T + 1 values). A rising EUR/USD means the dollar lost value:
    R_EUR = (1 + R_USD) x FX_{t-1} / FX_t - 1.
    """
    fx = np.asarray(usd_per_eur, dtype=float)
    assert len(fx) == len(usd_returns) + 1, "need the start-date rate plus one rate per month"
    fx_change = fx[1:] / fx[:-1]                       # growth of the euro's dollar price over each month
    if isinstance(usd_returns, pd.DataFrame):
        fx_change = fx_change[:, None]                 # same currency move for every portfolio (column)
    return (1 + usd_returns) / fx_change - 1


def eur_daily_returns(daily_returns, usd_per_eur, rf_usd, rf_eur, hedged=()):
    """Daily returns of each US-listed asset as seen by a euro investor, so a portfolio can hedge some assets and not others.

    Unhedged assets: (1 + R_USD) x FX_{d-1} / FX_d - 1, with the ECB EUR/USD rate (USD per euro) carried forward to each
    US trading day. Assets in `hedged`: (1 + R_USD) x exp((rf_EUR - rf_USD) / n) - 1, i.e. the month's interest-rate
    differential (monthly LOG rates, indexed by month) spread evenly over the n trading days of that month.
    Over a month these give exactly eur_unhedged / eur_hedged for a portfolio that is fully unhedged / fully hedged.
    """
    fx = usd_per_eur.sort_index().reindex(daily_returns.index, method="ffill")
    fx_change = (fx / fx.shift(1)).fillna(1.0)         # first day: no previous rate in the sample
    months = daily_returns.index.to_period("M")
    days_in_month = pd.Series(months, index=daily_returns.index).groupby(months).transform("count").values
    carry = np.exp((rf_eur.reindex(months).values - rf_usd.reindex(months).values) / days_in_month)
    out = (1 + daily_returns).div(fx_change, axis=0) - 1
    for asset in hedged:
        out[asset] = (1 + daily_returns[asset]) * carry - 1
    return out


def eur_hedged(usd_returns, rf_usd, rf_eur):
    """Approximate monthly returns for a euro investor who hedges the dollar exposure every month.

    A one-month currency forward locks in the interest-rate differential (covered interest parity):
    R_EUR = (1 + R_USD) x exp(rf_EUR - rf_USD) - 1, with rf the monthly LOG short rates (TB3MS and 3-month
    Euribor, as proxies for one-month rates). Ignores the cross-currency basis and the small unhedged gain or loss.
    """
    carry = np.exp(np.asarray(rf_eur, dtype=float) - np.asarray(rf_usd, dtype=float))
    if isinstance(usd_returns, pd.DataFrame):
        carry = carry[:, None]
    return (1 + usd_returns) * carry - 1


def check_aligned(*series):
    """Stop with a clear error if return series do not share exactly the same dates or contain gaps.

    pandas would otherwise align different dates silently and insert missing values into the statistics.
    """
    first = series[0].index
    for s in series[1:]:
        if not s.index.equals(first):
            raise ValueError("Return series are not on the same dates: align them before computing statistics.")
    if any(np.asarray(s.isna()).any() for s in series):
        raise ValueError("Missing values in the return series.")


def sharpe_difference_test(port_returns, bench_returns, rf, periods_per_year=12):
    """Is the difference between two Sharpe ratios statistically significant? (Jobson-Korkie test, Memmel 2003).

    Same inputs and log/excess-return conventions as performance_table. With monthly Sharpe ratios SR1, SR2, the
    correlation rho of the two excess-return series and T months:
    Var(SR1 - SR2) = [2 - 2 rho + 0.5 (SR1^2 + SR2^2 - 2 SR1 SR2 rho^2)] / T;  z = (SR1 - SR2) / sqrt(Var).
    Assumes returns are independent over time and roughly normal; p-value is two-sided.
    """
    check_aligned(port_returns, bench_returns, rf)
    ex1 = np.log1p(port_returns) - rf
    ex2 = np.log1p(bench_returns) - rf
    sr1, sr2 = ex1.mean() / ex1.std(), ex2.mean() / ex2.std()     # monthly Sharpe ratios
    rho = np.corrcoef(ex1, ex2)[0, 1]
    variance = (2 - 2 * rho + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2 * sr1 * sr2 * rho ** 2)) / len(ex1)
    z = (sr1 - sr2) / np.sqrt(variance)
    return {"Sharpe difference (annualized)": np.sqrt(periods_per_year) * (sr1 - sr2),
            "z-statistic": z,
            "p-value (two-sided)": math.erfc(abs(z) / math.sqrt(2))}


def performance_table(port_returns, bench_returns, rf, periods_per_year=12):
    """Annualized mean, volatility, Sharpe, alpha, beta (not annualized), information ratio, max drawdown.

    port_returns, bench_returns: monthly SIMPLE returns (same dates). rf: monthly LOG risk-free return
    on the same dates. Returns are converted to log returns (course convention) before the statistics.
    """
    check_aligned(port_returns, bench_returns, rf)
    n = periods_per_year
    r = np.log1p(port_returns)                         # monthly log returns
    rb = np.log1p(bench_returns)
    ex, exb = r - rf, rb - rf                          # excess returns over the risk-free rate
    beta = np.cov(ex, exb)[0, 1] / np.var(exb, ddof=1)  # cov / var (not annualized)
    alpha = ex.mean() - beta * exb.mean()              # monthly alpha
    resid = ex - alpha - beta * exb                    # regression residuals (for alpha's t-stat)
    se_alpha = np.sqrt((resid ** 2).sum() / (len(r) - 2)
                       * (1 / len(r) + exb.mean() ** 2 / ((exb - exb.mean()) ** 2).sum()))
    active = r - rb                                    # return relative to the benchmark
    te = active.std()                                  # 0 when a portfolio is compared with itself
    wealth = pd.Series(np.exp(np.concatenate([[0.0], r.cumsum()])))   # value 1 at the start, then each month-end
    return {
        "Annualized mean return": n * r.mean(),
        "Annualized volatility": np.sqrt(n) * r.std(),
        "Sharpe ratio": n * ex.mean() / (np.sqrt(n) * ex.std()),
        "Beta (not annualized)": beta,
        "Alpha (annualized)": n * alpha,
        "Alpha t-stat": alpha / se_alpha if se_alpha > 1e-12 else np.nan,     # undefined for the benchmark itself
        "Tracking error (annualized)": np.sqrt(n) * te,
        "Information ratio": n * active.mean() / (np.sqrt(n) * te) if te > 1e-12 else np.nan,
        "Max drawdown": max_drawdown(wealth),           # includes the starting value, so a loss in month 1 counts
    }


def alpha_newey_west_tstat(port_returns, bench_returns, rf, lags=6):
    """t-statistic of alpha with Newey-West (HAC) standard errors, robust to autocorrelation and heteroskedasticity.

    Same regression as performance_table: excess log return on the benchmark's excess log return, by OLS.
    Covariance of the coefficients: (X'X)^-1 S (X'X)^-1, with S = sum_t u_t^2 x_t x_t' plus, for each lag l,
    Bartlett weight (1 - l/(lags+1)) x sum_t u_t u_{t-l} (x_t x_{t-l}' + x_{t-l} x_t').
    """
    check_aligned(port_returns, bench_returns, rf)
    ex = (np.log1p(port_returns) - rf).to_numpy(dtype=float)
    exb = (np.log1p(bench_returns) - rf).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(ex)), exb])       # constant (alpha) and the benchmark (beta)
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ X.T @ ex                          # [alpha, beta], identical to cov/var
    u = ex - X @ coef                                  # residuals
    xu = X * u[:, None]                                # x_t u_t, one row per month
    S = xu.T @ xu
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = xu[lag:].T @ xu[:-lag]
        S += weight * (gamma + gamma.T)
    V = XtX_inv @ S @ XtX_inv
    return coef[0] / np.sqrt(V[0, 0]) if V[0, 0] > 1e-24 else np.nan   # undefined for the benchmark itself


def rolling_returns(monthly_returns, months):
    """Compounded return over every window of `months` consecutive months (what an investor who entered at
    any month-end and held for that long would have earned)."""
    return np.exp(np.log1p(monthly_returns).rolling(months).sum()) - 1
