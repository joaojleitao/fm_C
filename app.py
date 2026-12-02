"""Streamlit app: inverse-volatility ("risk-balanced") portfolio vs. benchmarks.

Run locally:  streamlit run app/app.py
All calculations come from strategy.py, which is identical to the functions in the notebook
(tests/test_consistency.py). With the default settings the app reproduces Table 2 of the prospectus.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))  # so "import strategy" works on Streamlit Cloud
import strategy  # noqa: E402

# ---- fixed sample and series: the same as the notebook ----
DATA_START, END_DATE = "2004-12-01", "2026-11-30"
FX_SERIES = "EXR/D.USD.EUR.SP00.A"                    # ECB EUR/USD reference rate (USD per EUR)
EURIBOR_SERIES = "FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"  # ECB 3-month Euribor, monthly average
REPO_URL = "https://github.com/joaojleitao/fm_C"
S, B, M = "Inverse-vol (strategy)", "60/40 (primary benchmark)", "SPY buy & hold"
COLORS = {S: "#14532D", B: "#6B6B6B", M: "#A6A6A6", "EW": "#B08D2E"}
ASSET_COLORS = {"SPY": "#14532D", "IEF": "#C8CEC9", "GLD": "#B08D2E"}
CURRENCIES = ["US dollars", "Euros, unhedged", "Euros, hedged", "Euros, recommended (bonds hedged)"]
LOOKBACK_DAYS = {1: 21, 3: 63, 6: 126, 12: 252, 24: 504}
# the prospectus settings: the app reproduces Table 2 with these
DEFAULTS = {"lookback": 12, "freq": "Monthly", "cost": 10, "start_year": 2006, "gold": True,
            "currency": "US dollars", "amount": 100_000}

st.set_page_config(page_title="Risk-Balanced Portfolio", layout="wide")
for key, value in DEFAULTS.items():                    # first visit: start from the prospectus settings
    st.session_state.setdefault(key, value)


def reset_to_prospectus():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Downloading data from Yahoo Finance, FRED and the ECB...")
def load_data():
    prices = strategy.download_prices(["SPY", "IEF", "GLD"], DATA_START, END_DATE)
    rf_usd = strategy.download_rf("TB3MS", DATA_START, END_DATE)
    try:                                               # euro data are optional: the USD view works without them
        fx = strategy.download_ecb(FX_SERIES, DATA_START, END_DATE)
        rf_eur = strategy.euribor_monthly(strategy.download_ecb(EURIBOR_SERIES, DATA_START[:7], END_DATE[:7]))
    except Exception:
        fx, rf_eur = None, None
    return prices.pct_change().iloc[1:], rf_usd, fx, rf_eur


# ---------------------------------------------------------------- sidebar: the user's assumptions
with st.sidebar:
    st.header("Assumptions")
    st.select_slider("Volatility lookback (months)", options=list(LOOKBACK_DAYS), key="lookback",
                     help="Trailing window of daily returns used to estimate each asset's volatility.")
    st.radio("Rebalancing frequency", ["Monthly", "Quarterly"], key="freq", horizontal=True)
    st.slider("Transaction cost (bps on every unit traded)", 0, 100, key="cost",
              help="cost = bps/10,000 × Σ|change in weights| at each rebalance. Benchmarks pay the same cost.")
    st.slider("First year of the backtest", 2006, 2024, key="start_year",
              help="All portfolios are bought at the close of the last trading day of the previous year.")
    st.toggle("Include gold (GLD)", key="gold",
              help="Off: the same rule on stocks and bonds only; the equal-weight benchmark becomes 50/50 SPY/IEF.")
    st.radio("Investor's currency", CURRENCIES, key="currency",
             help="Euro views use the ECB EUR/USD rate (unhedged) or a monthly currency hedge (covered interest parity), "
                  "with 3-month Euribor as the risk-free rate.")
    st.number_input("Amount invested at the start", 1_000, 10_000_000, step=10_000, key="amount")
    st.button("Reset to the prospectus settings", on_click=reset_to_prospectus, width="stretch")

cfg = {k: st.session_state[k] for k in DEFAULTS}
is_default = all(cfg[k] == DEFAULTS[k] for k in DEFAULTS if k != "amount")

st.title("Risk-balanced (inverse-volatility) portfolio")
st.caption("SPY (US equities) · IEF (7–10y US Treasuries) · GLD (gold). FM 2270 Financial Modeling, Nova SBE. "
           "Academic project: backtested results are hypothetical and do not guarantee future performance.")

try:
    daily_returns, rf_usd, fx_daily, rf_eur_monthly = load_data()
except Exception as e:  # show a clear message instead of a stack trace
    st.error(f"Data download failed ({e}). Yahoo Finance sometimes rate-limits: please reload in a minute.")
    st.stop()
if cfg["currency"] != "US dollars" and fx_daily is None:
    st.warning("The ECB data could not be downloaded, so results are shown in US dollars.")
    cfg["currency"] = "US dollars"

# ---------------------------------------------------------------- the backtest (same functions as the notebook)
lookback_days = LOOKBACK_DAYS[cfg["lookback"]]
freq = "M" if cfg["freq"] == "Monthly" else "Q"
tickers = ["SPY", "IEF", "GLD"] if cfg["gold"] else ["SPY", "IEF"]
start_year = cfg["start_year"]
while len(daily_returns.loc[:f"{start_year - 1}-12-31"]) < lookback_days:   # need a full window before the start
    start_year += 1
if start_year != cfg["start_year"]:
    st.info(f"A {cfg['lookback']}-month lookback needs {lookback_days} trading days of history before the first decision, "
            f"so the backtest starts in {start_year}.")
first_decision = daily_returns.loc[:f"{start_year - 1}-12-31"].index[-1]    # last trading day before the start year

dates = strategy.rebalance_dates(daily_returns, freq)
dates = dates[dates >= first_decision]
weights = strategy.inverse_vol_weights(daily_returns[tickers], dates, lookback_days)
monthly_dates = strategy.rebalance_dates(daily_returns, "M")
monthly_dates = monthly_dates[monthly_dates >= first_decision]
E = f"Equal weight 1/{len(tickers)}"
target_weights = {S: weights,
                  B: strategy.fixed_weights(monthly_dates, {"SPY": 0.6, "IEF": 0.4}),
                  E: strategy.fixed_weights(monthly_dates, {t: 1 / len(tickers) for t in tickers}),
                  M: strategy.fixed_weights(monthly_dates[:1], {"SPY": 1.0})}
portfolios = {k: strategy.backtest(daily_returns, w_k, cfg["cost"]) for k, w_k in target_weights.items()}
COLORS[E] = COLORS["EW"]
net_usd = pd.DataFrame({k: v["net"] for k, v in portfolios.items()})
rf = rf_usd.reindex(net_usd.index.to_period("M"))
rf.index = net_usd.index

# investor's currency
cur = "$"
net, rf_label = net_usd, "FRED TB3MS (3-month T-bill)"
if cfg["currency"] != "US dollars":
    cur, rf_label = "€", "3-month Euribor (ECB)"
    rf_eur = rf_eur_monthly.reindex(net_usd.index.to_period("M"))
    rf_eur.index = net_usd.index
    if cfg["currency"] == "Euros, unhedged":
        fx = fx_daily.reindex(pd.DatetimeIndex([first_decision]).append(net_usd.index), method="ffill")
        net = strategy.eur_unhedged(net_usd, fx.values)
    elif cfg["currency"] == "Euros, hedged":
        net = strategy.eur_hedged(net_usd, rf.values, rf_eur.values)
    else:   # recommended: bonds hedged, equities and gold unhedged (daily conversion, same weights and costs)
        daily_eur = strategy.eur_daily_returns(daily_returns, fx_daily, rf_usd, rf_eur_monthly, hedged=["IEF"])
        net = pd.DataFrame({k: strategy.backtest(daily_eur, w_k, cfg["cost"])["net"] for k, w_k in target_weights.items()})
    rf = rf_eur

cumulative = strategy.cumulative_index(net, first_decision)
perf = pd.DataFrame({k: strategy.performance_table(net[k], net[B], rf) for k in net})
perf.loc["Alpha t-stat (Newey-West)"] = {k: strategy.alpha_newey_west_tstat(net[k], net[B], rf, 6) for k in net}
perf.loc[["Alpha t-stat", "Alpha t-stat (Newey-West)", "Tracking error (annualized)", "Information ratio"], B] = np.nan
perf = perf.mask(perf.abs() < 1e-12, 0.0)               # benchmark vs itself: alpha is 0 up to rounding
perf.loc["Beta vs S&P 500 (not annualized)"] = {k: strategy.performance_table(net[k], net[M], rf)["Beta (not annualized)"] for k in net}
perf.loc["Compound annual growth"] = cumulative.iloc[-1] ** (12 / len(net)) - 1
perf.loc[f"Final value of {cur}{cfg['amount']:,.0f}"] = cumulative.iloc[-1] * cfg["amount"]
perf.loc["Average annual turnover"] = {k: v["turnover"].iloc[1:].sum() / (len(v) / 12) for k, v in portfolios.items()}
roll12 = strategy.rolling_returns(net, 12).dropna()
period = f"{net.index[0]:%b %Y} – {net.index[-1]:%b %Y}"

# ---------------------------------------------------------------- headline numbers
if is_default:
    st.success("These are the prospectus settings: the numbers match Table 2 of the prospectus.", icon=":material/check_circle:")
else:
    st.info("Settings differ from the prospectus. Use the button in the sidebar to go back.", icon=":material/tune:")
st.subheader(f"Strategy vs 60/40, {period}, net of costs, in {cfg['currency'][0].lower() + cfg['currency'][1:] if cfg['currency'] != 'US dollars' else 'US dollars'}")
k1, k2, k3, k4, k5 = st.columns(5)
pp = lambda x: f"{x:.1%}"
k1.metric("Annual growth (CAGR)", pp(perf.loc["Compound annual growth", S]),
          f"{(perf.loc['Compound annual growth', S] - perf.loc['Compound annual growth', B]) * 100:+.1f} pp vs 60/40", border=True)
k2.metric("Volatility (annualized)", pp(perf.loc["Annualized volatility", S]),
          f"{(perf.loc['Annualized volatility', S] - perf.loc['Annualized volatility', B]) * 100:+.1f} pp vs 60/40",
          delta_color="inverse", border=True)
k3.metric("Maximum drawdown", pp(perf.loc["Max drawdown", S]),
          f"{(perf.loc['Max drawdown', S] - perf.loc['Max drawdown', B]) * 100:+.1f} pp vs 60/40", delta_color="inverse", border=True)
k4.metric("Sharpe ratio", f"{perf.loc['Sharpe ratio', S]:.2f}",
          f"{perf.loc['Sharpe ratio', S] - perf.loc['Sharpe ratio', B]:+.2f} vs 60/40", border=True)
k5.metric("Worst 12 months", pp(roll12[S].min()), f"{(roll12[S].min() - roll12[B].min()) * 100:+.1f} pp vs 60/40", border=True)


def fmt_table(df, pct_rows, money_rows=()):
    shown = df.copy().astype(object)
    for row in df.index:
        shown.loc[row] = ["–" if pd.isna(x) else (f"{cur}{x:,.0f}" if row in money_rows else
                                                   f"{x:.2%}" if row in pct_rows else f"{x:.2f}") for x in df.loc[row]]
    return shown


def line_chart(frame, yaxis, log=False, percent=False, height=420):
    fig = go.Figure()
    for col in frame:
        fig.add_trace(go.Scatter(x=frame.index, y=frame[col], name=col, line=dict(color=COLORS[col], width=2.6 if col == S else 1.6,
                                 dash="dot" if col == M else ("dash" if col == E else "solid"))))
    fig.update_layout(height=height, margin=dict(l=70, r=10, t=10, b=10), hovermode="x unified", yaxis_title=yaxis,
                      legend=dict(orientation="h", y=1.02, x=0))
    if log:
        fig.update_yaxes(type="log", tickformat=",.0f", dtick="D2")   # plain numbers at 1, 2, 5 x 10^k
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


tab_perf, tab_risk, tab_weights, tab_years, tab_method = st.tabs(
    ["Performance", "Losses and holding periods", "Weights and risk", "Calendar years", "Method and disclosure"])

with tab_perf:
    st.plotly_chart(line_chart(cumulative * cfg["amount"], f"Value of {cur}{cfg['amount']:,.0f} (log scale)", log=True))
    rows = ["Annualized mean return", "Compound annual growth", "Annualized volatility", "Sharpe ratio", "Beta (not annualized)",
            "Alpha (annualized)", "Alpha t-stat", "Alpha t-stat (Newey-West)", "Tracking error (annualized)", "Information ratio",
            "Max drawdown", "Beta vs S&P 500 (not annualized)", f"Final value of {cur}{cfg['amount']:,.0f}", "Average annual turnover"]
    st.dataframe(fmt_table(perf.loc[rows], {"Annualized mean return", "Compound annual growth", "Annualized volatility",
                                            "Alpha (annualized)", "Tracking error (annualized)", "Max drawdown", "Average annual turnover"},
                           {f"Final value of {cur}{cfg['amount']:,.0f}"}), height=490)
    st.caption(f"Monthly log returns; mean ×12, volatility ×√12; Sharpe on excess returns over {rf_label}; beta and alpha from the "
               "excess-return regression on the 60/40 benchmark (beta not annualized, alpha ×12; OLS and Newey-West t-statistics); "
               "information ratio and tracking error vs 60/40; maximum drawdown on month-end values.")
    sharpe_test = strategy.sharpe_difference_test(net[S], net[B], rf)
    st.markdown(f"**Is the Sharpe ratio difference vs 60/40 significant?** Difference {sharpe_test['Sharpe difference (annualized)']:+.2f}, "
                f"Jobson-Korkie/Memmel z = {sharpe_test['z-statistic']:.2f}, p = {sharpe_test['p-value (two-sided)']:.2f}"
                + (" → not significant at 5%." if sharpe_test["p-value (two-sided)"] > 0.05 else " → significant at 5%."))
    st.download_button("Download monthly returns (CSV)", net.to_csv().encode(), "monthly_returns.csv", "text/csv")

with tab_risk:
    drawdowns = -(1 - cumulative / cumulative.cummax())
    st.markdown("**Drawdown from the previous peak** (month-end values)")
    st.plotly_chart(line_chart(drawdowns[[S, B, M]], "Drawdown", percent=True, height=330))
    rolling_vol = (np.log1p(net).rolling(36).std() * np.sqrt(12)).dropna()
    if not rolling_vol.empty:
        st.markdown("**36-month rolling volatility** (annualized)")
        st.plotly_chart(line_chart(rolling_vol[[S, B, M]], "Volatility", percent=True, height=280))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Deepest losses**")
        eps = []
        for col in [S, B, M]:
            for _, e in strategy.drawdown_episodes(cumulative[col], 2).iterrows():
                eps.append({"Portfolio": col, "Peak": f"{e['peak']:%b %Y}", "Trough": f"{e['trough']:%b %Y}",
                            "Recovered": "not yet" if pd.isna(e["recovery"]) else f"{e['recovery']:%b %Y}",
                            "Depth": f"{e['depth']:.1%}"})
        st.dataframe(pd.DataFrame(eps), hide_index=True)
    with c2:
        st.markdown("**Outcomes over every holding period** (entry at any month-end)")
        out = []
        for months in [12, 60]:
            roll = strategy.rolling_returns(net, months).dropna()
            if roll.empty:
                continue
            for col in [S, B, M]:
                out.append({"Horizon": f"{months // 12} year{'s' if months > 12 else ''}", "Portfolio": col,
                            "Chance of a loss": f"{(roll[col] < 0).mean():.0%}", "Worst": f"{roll[col].min():.1%}",
                            "5th percentile": f"{roll[col].quantile(0.05):.1%}", "Median": f"{roll[col].median():.1%}"})
        st.dataframe(pd.DataFrame(out), hide_index=True)

with tab_weights:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Strategy weights at each rebalance date** (capital)")
        fig = go.Figure()
        for t in weights.columns:
            fig.add_trace(go.Scatter(x=weights.index, y=weights[t], name=t, stackgroup="w", line=dict(width=0.5, color=ASSET_COLORS[t])))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(tickformat=".0%", range=[0, 1]),
                          hovermode="x unified", legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig)
        st.caption(f"Latest weights ({weights.index[-1]:%d %b %Y}): "
                   + ", ".join(f"{k} {v:.1%}" for k, v in weights.iloc[-1].items()))
    with c2:
        st.markdown("**Average share of portfolio risk** (ex ante)")
        rc = {S: strategy.risk_contributions(daily_returns, weights, lookback_days).mean(),
              B: strategy.risk_contributions(daily_returns, strategy.fixed_weights(monthly_dates, {"SPY": 0.6, "IEF": 0.4}), lookback_days).mean(),
              E: strategy.risk_contributions(daily_returns, strategy.fixed_weights(monthly_dates, {t: 1 / len(tickers) for t in tickers}),
                                             lookback_days).mean()}
        rc = pd.DataFrame(rc).T.reindex(columns=tickers).fillna(0.0)
        fig = go.Figure()
        for t in tickers:
            fig.add_trace(go.Bar(y=rc.index, x=rc[t], name=t, orientation="h", marker_color=ASSET_COLORS[t],
                                 text=[f"{v:.0%}" if v > 0.06 else "" for v in rc[t]], textposition="inside"))
        fig.update_layout(barmode="stack", height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(tickformat=".0%", range=[0, 1]),
                          legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig)
        st.caption("RCᵢ = wᵢ(Σw)ᵢ / w′Σw with the covariance of the same trailing window. Equal shares would be full risk parity: "
                   "inverse volatility ignores correlations, so it is not.")

with tab_years:
    yearly = strategy.yearly_returns(net)
    fig = go.Figure()
    for col in [S, B]:
        fig.add_trace(go.Bar(x=[str(y) for y in yearly.index], y=yearly[col], name=col, marker_color=COLORS[col]))
    fig.update_layout(barmode="group", height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(tickformat=".0%"),
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig)
    full = yearly.loc[:net.index[-1].year - 1] if net.index[-1].month != 12 else yearly   # leave out a year-to-date year
    wins = int((full[S] > full[B]).sum())
    st.markdown(f"The strategy beat the 60/40 in **{wins} of {len(full)}** full calendar years"
                f"{f' ({yearly.index[-1]} is shown year to date)' if net.index[-1].month != 12 else ''}. "
                "It is built for smaller losses, not to beat a 60/40 every year.")
    st.dataframe(yearly.style.format("{:.1%}"))

with tab_method:
    st.markdown(f"""
**Rule.** At each rebalance date *t* (last trading day of the month or quarter), each asset's volatility σᵢ is the standard deviation of its
daily returns over the trailing window, up to and including *t*; weights wᵢ = (1/σᵢ) / Σⱼ(1/σⱼ). They are bought at the close of *t* and
earn returns from the next trading day; holdings drift between rebalances. Costs: bps × Σ|target − drifted weight|, including the first purchase.

**Data (APIs).** Yahoo Finance adjusted prices (dividends and splits) via `yfinance`; FRED TB3MS; ECB EUR/USD reference rate and 3-month
Euribor. Sample fixed at {DATA_START} – {END_DATE}.

**Benchmarks.** 60/40 SPY/IEF and equal weight, rebalanced monthly; SPY buy and hold. All start in cash on the same date and pay the same costs.

**Euro views.** Unhedged: (1 + R$)·FXₜ₋₁/FXₜ − 1. Hedged: (1 + R$)·exp(rf€ − rf$) − 1 (monthly hedge, covered interest parity approximation). Recommended: the same conversions applied
day by day, with only the bond ETF (IEF) hedged.

**Consistency.** Every number comes from `strategy.py`, whose functions are identical to the notebook's (checked by an automated test).
Inverse volatility is not full risk parity: it ignores correlations.

**AI disclosure.** Built with Claude Code (Anthropic) and reviewed with independent AI reviewer agents and OpenAI Codex; checked with automated
tests and an independent re-implementation of the backtest.

Source code: {REPO_URL}
""")
