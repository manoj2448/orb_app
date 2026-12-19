import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dataclasses import dataclass
from typing import List, Dict
import yfinance as yf

st.set_page_config(page_title="ORB-VWAP Compounder V2", page_icon="📈", layout="wide")

DEFAULT_TICKERS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "ITC.NS", "BAJFINANCE.NS", "TATAMOTORS.NS", "MARUTI.NS", "SUNPHARMA.NS"
]

@dataclass
class TradeConfig:
    initial_capital: float = 100_000.0
    risk_per_trade_pct: float = 0.0075
    daily_loss_limit_pct: float = 0.015
    reward_risk_ratio: float = 2.2
    round_trip_brokerage: float = 60.0
    stt_and_charges_pct: float = 0.00035
    rvol_threshold: float = 1.8
    max_leverage: float = 2.0
    min_sl_pct: float = 0.004           # 0.40% minimum stop-loss floor
    fee_viability_mult: float = 3.0     # Target gross must be >= 3x actual total fees
    max_trades_per_day: int = 2         # Daily overtrading cap
    direction_mode: str = "BOTH"        # BOTH, LONG, SHORT
    entry_start: str = "09:35"
    entry_end: str = "11:30"

def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]

    if df.index.tz is None:
        df.index = pd.to_datetime(df.index).tz_localize("Asia/Kolkata")
    else:
        df.index = pd.to_datetime(df.index).tz_convert("Asia/Kolkata")

    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    df['date'] = df.index.date

    # Intraday VWAP
    tp = (df['high'] + df['low'] + df['close']) / 3
    df['pv'] = tp * df['volume']
    df['cum_pv'] = df.groupby('date')['pv'].cumsum()
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    df['vwap'] = df['cum_pv'] / df['cum_vol'].replace(0, np.nan)

    # ATR(14) & Relative Volume
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    df['vol_ma20'] = df['volume'].rolling(20).mean()
    df['rvol'] = df['volume'] / df['vol_ma20'].replace(0, np.nan)
    return df

@st.cache_data(ttl=900, show_spinner=False)
def fetch_yfinance_data(tickers: List[str], period: str, interval: str) -> Dict[str, pd.DataFrame]:
    data = {}
    for sym in tickers:
        try:
            raw = yf.download(sym, period=period, interval=interval, progress=False)
            if raw is not None and not raw.empty:
                data[sym] = prepare_indicators(raw)
        except Exception:
            continue
    return data

def run_compounding_backtest(stock_data: Dict[str, pd.DataFrame], cfg: TradeConfig) -> pd.DataFrame:
    equity = cfg.initial_capital
    trade_log: List[dict] = []
    all_dates = sorted(set(d for df in stock_data.values() for d in df.index.date))

    for day in all_dates:
        day_start_equity = equity
        daily_pnl = 0.0
        daily_trades = 0
        risk_budget = equity * cfg.risk_per_trade_pct
        max_daily_loss = day_start_equity * cfg.daily_loss_limit_pct

        for symbol, raw_df in stock_data.items():
            if daily_pnl <= -max_daily_loss or daily_trades >= cfg.max_trades_per_day:
                break

            day_df = raw_df[raw_df.index.date == day]
            if len(day_df) < 6:
                continue

            # Opening Range: first 15 minutes (09:15 - 09:29)
            or_df = day_df.between_time("09:15", "09:29")
            if or_df.empty:
                continue

            or_high = or_df['high'].max()
            or_low = or_df['low'].min()
            or_mid = (or_high + or_low) / 2

            entry_df = day_df.between_time(cfg.entry_start, cfg.entry_end)
            position = None

            for ts, row in entry_df.iterrows():
                if np.isnan(row['vwap']) or np.isnan(row['atr14']) or np.isnan(row['rvol']):
                    continue
                if row['rvol'] < cfg.rvol_threshold:
                    continue

                entry_price = row['close']
                min_sl_abs = entry_price * cfg.min_sl_pct

                # LONG Setup
                if cfg.direction_mode in ("BOTH", "LONG") and entry_price > or_high and entry_price > row['vwap']:
                    raw_sl_dist = min(entry_price - or_mid, 1.2 * row['atr14'])
                    if raw_sl_dist <= 0:
                        continue
                    sl_dist = max(raw_sl_dist, min_sl_abs)  # Enforce minimum SL floor
                    direction = "LONG"
                    sl_price = entry_price - sl_dist
                    target_price = entry_price + (sl_dist * cfg.reward_risk_ratio)

                # SHORT Setup
                elif cfg.direction_mode in ("BOTH", "SHORT") and entry_price < or_low and entry_price < row['vwap']:
                    raw_sl_dist = min(or_mid - entry_price, 1.2 * row['atr14'])
                    if raw_sl_dist <= 0:
                        continue
                    sl_dist = max(raw_sl_dist, min_sl_abs)  # Enforce minimum SL floor
                    direction = "SHORT"
                    sl_price = entry_price + sl_dist
                    target_price = entry_price - (sl_dist * cfg.reward_risk_ratio)
                else:
                    continue

                qty_by_risk = int(risk_budget // sl_dist)
                qty_by_margin = int((equity * cfg.max_leverage) // entry_price)
                qty = min(qty_by_risk, qty_by_margin)
                if qty <= 0:
                    continue

                # REAL Turnover-Fee Viability Check
                est_turnover = (entry_price + target_price) * qty
                est_total_fees = cfg.round_trip_brokerage + (est_turnover * cfg.stt_and_charges_pct)
                potential_gross = abs(target_price - entry_price) * qty

                if potential_gross < (est_total_fees * cfg.fee_viability_mult):
                    continue

                position = {
                    'symbol': symbol, 'date': day, 'direction': direction,
                    'entry_time': ts, 'entry_price': entry_price,
                    'sl': sl_price, 'target': target_price, 'qty': qty,
                    'sl_pct': (sl_dist / entry_price) * 100
                }
                break

            if not position:
                continue

            post_entry_df = day_df.loc[position['entry_time']:].between_time(cfg.entry_start, "15:15").iloc[1:]
            exit_price = post_entry_df['close'].iloc[-1] if not post_entry_df.empty else position['entry_price']
            exit_reason = "TIME_EXIT_1515"
            exit_time = post_entry_df.index[-1] if not post_entry_df.empty else position['entry_time']

            for ts, row in post_entry_df.iterrows():
                if position['direction'] == "LONG":
                    if row['low'] <= position['sl']:
                        exit_price, exit_reason, exit_time = position['sl'], "STOP_LOSS", ts
                        break
                    if row['high'] >= position['target']:
                        exit_price, exit_reason, exit_time = position['target'], "TARGET", ts
                        break
                else:
                    if row['high'] >= position['sl']:
                        exit_price, exit_reason, exit_time = position['sl'], "STOP_LOSS", ts
                        break
                    if row['low'] <= position['target']:
                        exit_price, exit_reason, exit_time = position['target'], "TARGET", ts
                        break

            gross_pnl = (
                (exit_price - position['entry_price']) * position['qty']
                if position['direction'] == "LONG"
                else (position['entry_price'] - exit_price) * position['qty']
            )
            turnover = (position['entry_price'] + exit_price) * position['qty']
            total_fees = cfg.round_trip_brokerage + (turnover * cfg.stt_and_charges_pct)
            net_pnl = gross_pnl - total_fees

            equity += net_pnl
            daily_pnl += net_pnl
            daily_trades += 1

            trade_log.append({
                'date': str(day), 'symbol': position['symbol'], 'direction': position['direction'],
                'entry_time': position['entry_time'].strftime("%H:%M"),
                'exit_time': exit_time.strftime("%H:%M"),
                'qty': position['qty'], 'entry': round(position['entry_price'], 2),
                'sl': round(position['sl'], 2), 'sl_pct': round(position['sl_pct'], 2),
                'target': round(position['target'], 2), 'exit': round(exit_price, 2),
                'reason': exit_reason, 'gross_pnl': round(gross_pnl, 2),
                'fees': round(total_fees, 2), 'net_pnl': round(net_pnl, 2),
                'equity_after': round(equity, 2)
            })

    return pd.DataFrame(trade_log)

def compute_metrics(df_trades: pd.DataFrame, initial_capital: float) -> dict:
    if df_trades.empty:
        return {}
    df_trades = df_trades.copy()
    df_trades['peak'] = df_trades['equity_after'].cummax().clip(lower=initial_capital)
    df_trades['drawdown_pct'] = ((df_trades['equity_after'] - df_trades['peak']) / df_trades['peak']) * 100

    wins = df_trades[df_trades['net_pnl'] > 0]
    losses = df_trades[df_trades['net_pnl'] <= 0]
    total_trades = len(df_trades)
    win_rate = (len(wins) / total_trades) * 100
    gross_profit = wins['net_pnl'].sum()
    gross_loss = abs(losses['net_pnl'].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    final_equity = df_trades['equity_after'].iloc[-1]
    net_return_pct = ((final_equity - initial_capital) / initial_capital) * 100
    max_dd_pct = df_trades['drawdown_pct'].min()

    return {
        "final_equity": final_equity, "net_pnl": final_equity - initial_capital,
        "gross_pnl": df_trades['gross_pnl'].sum(),
        "net_return_pct": net_return_pct, "total_trades": total_trades,
        "win_rate": win_rate, "profit_factor": profit_factor,
        "max_dd_pct": max_dd_pct, "total_fees": df_trades['fees'].sum(),
        "df_with_dd": df_trades
    }

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Strategy Parameters (V2)")
initial_capital = st.sidebar.number_input("Starting Capital (₹)", min_value=10_000, max_value=10_000_000, value=100_000, step=10_000)
risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.25, 2.0, 0.75, 0.05) / 100
daily_loss_pct = st.sidebar.slider("Daily Loss Circuit Breaker (%)", 0.5, 5.0, 1.5, 0.25) / 100
rr_ratio = st.sidebar.slider("Reward-to-Risk Ratio (R)", 1.0, 4.0, 2.2, 0.1)
rvol_thresh = st.sidebar.slider("Min Relative Volume (RVOL)", 1.0, 4.0, 1.8, 0.1)

st.sidebar.divider()
st.sidebar.subheader("🛡️ V2 Fee & Noise Fixes")
min_sl_pct = st.sidebar.slider("Min Stop-Loss Floor (%)", 0.10, 1.50, 0.40, 0.05) / 100
max_lev = st.sidebar.slider("Max MIS Leverage (x)", 1.0, 5.0, 2.0, 0.5)
max_trades_day = st.sidebar.slider("Max Trades per Day", 1, 6, 2, 1)
fee_mult = st.sidebar.slider("Min Gross / Total Fees Multiple", 1.5, 6.0, 3.0, 0.5)
direction_mode = st.sidebar.selectbox("Direction Filter", ["BOTH", "SHORT", "LONG"], index=0)

col_t1, col_t2 = st.sidebar.columns(2)
entry_start = col_t1.text_input("Entry Start", value="09:35")
entry_end = col_t2.text_input("Entry End", value="11:30")

st.sidebar.divider()
st.sidebar.subheader("💸 Fees & Taxes")
brokerage = st.sidebar.number_input("Round-Trip Brokerage (₹)", 0.0, 200.0, 60.0, 5.0)
stt_pct = st.sidebar.number_input("STT & Other Charges (%)", 0.0, 0.2, 0.035, 0.005, format="%.3f") / 100

st.sidebar.divider()
st.sidebar.subheader("📥 Data Source")
data_source = st.sidebar.radio("Choose input", ["Live yfinance", "Upload CSV files"])

tickers_input, period, interval, uploaded_files = "", "60d", "15m", None
if data_source == "Live yfinance":
    tickers_input = st.sidebar.text_area("NSE Tickers (comma-separated)", value=", ".join(DEFAULT_TICKERS), height=100)
    col_p, col_i = st.sidebar.columns(2)
    period = col_p.selectbox("Lookback", ["15d", "30d", "60d"], index=2)
    interval = col_i.selectbox("Candle", ["5m", "15m"], index=1)
else:
    uploaded_files = st.sidebar.file_uploader("Upload OHLCV CSVs", type=["csv"], accept_multiple_files=True)

run_btn = st.sidebar.button("🚀 Run Backtest", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Main Dashboard
# ---------------------------------------------------------------------------
st.title("📈 ORB-VWAP Compounder V2")
st.caption("Includes minimum SL floor, real turnover-fee viability check, daily trade cap, and 5m/15m candle selector.")

if run_btn:
    cfg = TradeConfig(
        initial_capital=float(initial_capital), risk_per_trade_pct=risk_pct,
        daily_loss_limit_pct=daily_loss_pct, reward_risk_ratio=rr_ratio,
        round_trip_brokerage=brokerage, stt_and_charges_pct=stt_pct,
        rvol_threshold=rvol_thresh, max_leverage=max_lev,
        min_sl_pct=min_sl_pct, fee_viability_mult=fee_mult,
        max_trades_per_day=max_trades_day, direction_mode=direction_mode,
        entry_start=entry_start.strip(), entry_end=entry_end.strip()
    )
    stock_data: Dict[str, pd.DataFrame] = {}

    with st.spinner("Loading market data and running V2 simulation..."):
        if data_source == "Live yfinance":
            tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
            stock_data = fetch_yfinance_data(tickers, period, interval)
        else:
            if not uploaded_files:
                st.warning("Please upload at least one CSV file.")
                st.stop()
            for f in uploaded_files:
                try:
                    raw = pd.read_csv(f, index_col=0, parse_dates=True)
                    stock_data[f.name.replace(".csv", "").upper()] = prepare_indicators(raw)
                except Exception as e:
                    st.error(f"Could not parse {f.name}: {e}")

        if not stock_data:
            st.error("No valid OHLCV data loaded. Check ticker symbols or CSV format.")
            st.stop()

        trades_df = run_compounding_backtest(stock_data, cfg)

    if trades_df.empty:
        st.info("No trades triggered with the current filters. Try lowering Min Gross / Total Fees Multiple or Min Relative Volume.")
        st.stop()

    metrics = compute_metrics(trades_df, cfg.initial_capital)
    df_plot = metrics["df_with_dd"].copy()
    df_plot["trade_num"] = range(1, len(df_plot) + 1)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final Equity", f"₹{metrics['final_equity']:,.2f}", f"{metrics['net_return_pct']:+.2f}%")
    c2.metric("Net P&L (After Fees)", f"₹{metrics['net_pnl']:,.2f}", f"Gross: ₹{metrics['gross_pnl']:,.0f} | Fees: ₹{metrics['total_fees']:,.0f}")
    c3.metric("Win Rate", f"{metrics['win_rate']:.1f}%", f"{metrics['total_trades']} trades")
    pf_str = f"{metrics['profit_factor']:.2f}" if metrics['profit_factor'] != float('inf') else "∞"
    c4.metric("Profit Factor", pf_str)
    c5.metric("Max Drawdown", f"{metrics['max_dd_pct']:.2f}%")

    tab_charts, tab_breakdown, tab_log = st.tabs(["📊 Equity & Drawdown", "🔍 Breakdown", "📋 Trade Log"])

    with tab_charts:
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=df_plot["trade_num"], y=df_plot["equity_after"], mode="lines+markers",
            name="Equity (₹)", line=dict(color="#10b981", width=2.5),
            hovertemplate="Trade #%{x}<br>Date: %{customdata[0]}<br>Symbol: %{customdata[1]}<br>Equity: ₹%{y:,.2f}<extra></extra>",
            customdata=df_plot[["date", "symbol"]].values
        ))
        fig_eq.add_hline(y=cfg.initial_capital, line_dash="dash", line_color="gray", annotation_text="Starting Capital")
        fig_eq.update_layout(title="Equity Curve (Compounding)", xaxis_title="Trade Number", yaxis_title="Account Equity (₹)", height=380, margin=dict(l=20, r=20, t=40, b=20), template="plotly_dark")
        st.plotly_chart(fig_eq, use_container_width=True)

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=df_plot["trade_num"], y=df_plot["drawdown_pct"], fill="tozeroy", mode="lines",
            name="Drawdown %", line=dict(color="#ef4444", width=2),
            hovertemplate="Trade #%{x}<br>Drawdown: %{y:.2f}%<extra></extra>"
        ))
        fig_dd.update_layout(title="Underwater Drawdown (%)", xaxis_title="Trade Number", yaxis_title="Drawdown (%)", height=260, margin=dict(l=20, r=20, t=40, b=20), template="plotly_dark")
        st.plotly_chart(fig_dd, use_container_width=True)

    with tab_breakdown:
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**By Direction**")
            dir_summary = trades_df.groupby("direction").agg(
                trades=("net_pnl", "count"),
                gross_pnl=("gross_pnl", "sum"),
                fees=("fees", "sum"),
                net_pnl=("net_pnl", "sum")
            ).round(2)
            st.dataframe(dir_summary, use_container_width=True)
        with b2:
            st.markdown("**By Exit Reason**")
            res_summary = trades_df.groupby("reason").agg(
                trades=("net_pnl", "count"),
                gross_pnl=("gross_pnl", "sum"),
                fees=("fees", "sum"),
                net_pnl=("net_pnl", "sum")
            ).round(2)
            st.dataframe(res_summary, use_container_width=True)

        st.markdown("**By Stock Symbol (sorted by Net P&L)**")
        sym_summary = trades_df.groupby("symbol").agg(
            trades=("net_pnl", "count"),
            gross_pnl=("gross_pnl", "sum"),
            fees=("fees", "sum"),
            net_pnl=("net_pnl", "sum")
        ).round(2).sort_values("net_pnl", ascending=False)
        st.dataframe(sym_summary, use_container_width=True)

    with tab_log:
        st.download_button("⬇️ Download Trade Log (CSV)", data=trades_df.to_csv(index=False).encode("utf-8"), file_name="orb_compounder_v2_tradelog.csv", mime="text/csv")
        st.dataframe(trades_df, use_container_width=True, height=400)
else:
    st.info("Configure your V2 parameters in the left sidebar and click **Run Backtest**.")
