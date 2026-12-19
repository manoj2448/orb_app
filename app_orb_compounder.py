import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dataclasses import dataclass
from typing import List, Dict
import yfinance as yf

st.set_page_config(page_title="365-Day Swing Compounder", page_icon="📈", layout="wide")

DEFAULT_TICKERS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "ITC.NS", "BAJFINANCE.NS", "TATAMOTORS.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TRENT.NS", "BEL.NS", "HAL.NS", "DIXON.NS", "M&M.NS"
]

@dataclass
class SwingConfig:
    initial_capital: float = 100_000.0
    risk_per_trade_pct: float = 0.015    # 1.5% equity risk per trade
    max_positions: int = 3               # Max concurrent swing positions
    reward_risk_ratio: float = 2.5       # Target = 2.5R
    max_hold_days: int = 15              # Time-based exit
    round_trip_brokerage: float = 60.0   # ₹60 Groww round-trip
    stt_and_charges_pct: float = 0.0011  # ~0.11% delivery STT + taxes (one-way avg approx on turnover)
    breakout_lookback: int = 20          # 20-day high breakout
    rvol_threshold: float = 1.3          # Volume > 1.3x 20-day avg

def prepare_daily(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['donchian_high'] = df['high'].rolling(lookback).max().shift(1)
    df['vol_ma20'] = df['volume'].rolling(20).mean()
    df['rvol'] = df['volume'] / df['vol_ma20'].replace(0, np.nan)

    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    return df

@st.cache_data(ttl=900, show_spinner=False)
def fetch_daily_data(tickers: List[str], period: str, lookback: int) -> Dict[str, pd.DataFrame]:
    data = {}
    for sym in tickers:
        try:
            raw = yf.download(sym, period=period, interval="1d", progress=False)
            if raw is not None and len(raw) > 60:
                data[sym] = prepare_daily(raw, lookback)
        except Exception:
            continue
    return data

def run_swing_backtest(stock_data: Dict[str, pd.DataFrame], cfg: SwingConfig) -> pd.DataFrame:
    all_dates = sorted(set(d for df in stock_data.values() for d in df.index))
    equity = cfg.initial_capital
    open_positions: Dict[str, dict] = {}
    trade_log: List[dict] = []

    for dt in all_dates:
        # 1) Check exits for open positions
        to_close = []
        for sym, pos in open_positions.items():
            df = stock_data[sym]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            pos['days_held'] += 1

            exit_price, reason = None, None
            if row['low'] <= pos['sl']:
                exit_price, reason = pos['sl'], "STOP_LOSS"
            elif row['high'] >= pos['target']:
                exit_price, reason = pos['target'], "TARGET"
            elif pos['days_held'] >= cfg.max_hold_days:
                exit_price, reason = row['close'], "TIME_EXIT"

            if exit_price is not None:
                gross_pnl = (exit_price - pos['entry']) * pos['qty']
                turnover = (pos['entry'] + exit_price) * pos['qty']
                fees = cfg.round_trip_brokerage + (turnover * cfg.stt_and_charges_pct)
                net_pnl = gross_pnl - fees
                equity += net_pnl

                trade_log.append({
                    'entry_date': pos['entry_date'].strftime("%Y-%m-%d"),
                    'exit_date': dt.strftime("%Y-%m-%d"),
                    'symbol': sym,
                    'days_held': pos['days_held'],
                    'qty': pos['qty'],
                    'entry': round(pos['entry'], 2),
                    'sl': round(pos['sl'], 2),
                    'target': round(pos['target'], 2),
                    'exit': round(exit_price, 2),
                    'reason': reason,
                    'gross_pnl': round(gross_pnl, 2),
                    'fees': round(fees, 2),
                    'net_pnl': round(net_pnl, 2),
                    'equity_after': round(equity, 2)
                })
                to_close.append(sym)

        for sym in to_close:
            del open_positions[sym]

        # 2) Scan for new entries if slots available
        if len(open_positions) >= cfg.max_positions:
            continue

        risk_budget = equity * cfg.risk_per_trade_pct
        max_alloc_per_pos = equity / cfg.max_positions

        for sym, df in stock_data.items():
            if len(open_positions) >= cfg.max_positions:
                break
            if sym in open_positions or dt not in df.index:
                continue

            row = df.loc[dt]
            if np.isnan(row['donchian_high']) or np.isnan(row['atr14']) or np.isnan(row['rvol']):
                continue

            # Long momentum breakout: close > 20-day high, above 50 EMA, elevated volume
            if (
                row['close'] > row['donchian_high']
                and row['close'] > row['ema50']
                and row['rvol'] >= cfg.rvol_threshold
            ):
                entry = row['close']
                sl_dist = 2.0 * row['atr14']
                if sl_dist <= 0:
                    continue
                sl = entry - sl_dist
                target = entry + (sl_dist * cfg.reward_risk_ratio)

                qty_by_risk = int(risk_budget // sl_dist)
                qty_by_cap = int(max_alloc_per_pos // entry)
                qty = min(qty_by_risk, qty_by_cap)
                if qty <= 0:
                    continue

                open_positions[sym] = {
                    'entry_date': dt, 'entry': entry, 'sl': sl, 'target': target,
                    'qty': qty, 'days_held': 0
                }

    return pd.DataFrame(trade_log)

# Sidebar
st.sidebar.header("⚙️ 365-Day Swing Parameters")
initial_capital = st.sidebar.number_input("Starting Capital (₹)", 10_000, 10_000_000, 100_000, 10_000)
period = st.sidebar.selectbox("Lookback Period", ["1y", "2y", "3y", "5y"], index=0)
risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.5, 3.0, 1.5, 0.25) / 100
max_pos = st.sidebar.slider("Max Concurrent Positions", 1, 6, 3, 1)
rr_ratio = st.sidebar.slider("Reward-to-Risk Ratio (R)", 1.5, 5.0, 2.5, 0.25)
lookback = st.sidebar.slider("Breakout Lookback (Days)", 10, 50, 20, 5)
rvol_thresh = st.sidebar.slider("Min Volume Multiple (RVOL)", 1.0, 3.0, 1.3, 0.1)
max_hold = st.sidebar.slider("Max Hold Days", 5, 40, 15, 5)

st.sidebar.divider()
st.sidebar.subheader("💸 Fees & Taxes (Delivery/Swing)")
brokerage = st.sidebar.number_input("Round-Trip Brokerage (₹)", 0.0, 200.0, 60.0, 5.0)
stt_pct = st.sidebar.number_input("STT & Charges (% on turnover)", 0.0, 0.3, 0.11, 0.01, format="%.2f") / 100

tickers_input = st.sidebar.text_area("NSE Tickers", value=", ".join(DEFAULT_TICKERS), height=110)
run_btn = st.sidebar.button("🚀 Run 365-Day Backtest", type="primary", use_container_width=True)

st.title("📈 365-Day Swing Momentum Compounder")
st.caption("Daily-candle Donchian Breakout + 50 EMA Trend Filter + RVOL + Dynamic Equity Compounding (no yfinance 60-day cap).")

if run_btn:
    cfg = SwingConfig(
        initial_capital=float(initial_capital), risk_per_trade_pct=risk_pct,
        max_positions=max_pos, reward_risk_ratio=rr_ratio, max_hold_days=max_hold,
        round_trip_brokerage=brokerage, stt_and_charges_pct=stt_pct,
        breakout_lookback=lookback, rvol_threshold=rvol_thresh
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    with st.spinner(f"Fetching {period} daily data for {len(tickers)} stocks..."):
        data = fetch_daily_data(tickers, period, lookback)
        if not data:
            st.error("No data fetched. Check ticker symbols.")
            st.stop()
        trades_df = run_swing_backtest(data, cfg)

    if trades_df.empty:
        st.info("No trades triggered. Try lowering RVOL or Breakout Lookback.")
        st.stop()

    trades_df['peak'] = trades_df['equity_after'].cummax().clip(lower=cfg.initial_capital)
    trades_df['drawdown_pct'] = ((trades_df['equity_after'] - trades_df['peak']) / trades_df['peak']) * 100

    wins = trades_df[trades_df['net_pnl'] > 0]
    losses = trades_df[trades_df['net_pnl'] <= 0]
    win_rate = (len(wins) / len(trades_df)) * 100
    pf = (wins['net_pnl'].sum() / abs(losses['net_pnl'].sum())) if len(losses) > 0 and losses['net_pnl'].sum() != 0 else float('inf')
    final_eq = trades_df['equity_after'].iloc[-1]
    net_pnl = final_eq - cfg.initial_capital

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final Equity", f"₹{final_eq:,.2f}", f"{(net_pnl/cfg.initial_capital)*100:+.2f}%")
    c2.metric("Net P&L (After Fees)", f"₹{net_pnl:,.2f}", f"Gross: ₹{trades_df['gross_pnl'].sum():,.0f} | Fees: ₹{trades_df['fees'].sum():,.0f}")
    c3.metric("Win Rate", f"{win_rate:.1f}%", f"{len(trades_df)} trades")
    c4.metric("Profit Factor", f"{pf:.2f}" if pf != float('inf') else "∞")
    c5.metric("Max Drawdown", f"{trades_df['drawdown_pct'].min():.2f}%")

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=list(range(1, len(trades_df)+1)), y=trades_df['equity_after'], mode='lines+markers', line=dict(color='#10b981', width=2.5)))
    fig_eq.add_hline(y=cfg.initial_capital, line_dash="dash", line_color="gray")
    fig_eq.update_layout(title="Equity Curve (Compounding)", xaxis_title="Trade #", yaxis_title="Equity (₹)", template="plotly_dark", height=380)
    st.plotly_chart(fig_eq, use_container_width=True)

    st.download_button("⬇️ Download 365-Day Trade Log (CSV)", trades_df.to_csv(index=False).encode("utf-8"), "swing_365_tradelog.csv", "text/csv")
    st.dataframe(trades_df, use_container_width=True, height=380)
