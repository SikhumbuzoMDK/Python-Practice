import io

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta

from data_fetcher import (
    fetch_ohlcv,
    generate_synthetic_data,
    SUPPORTED_INSTRUMENTS,
    INTERVAL_PERIODS,
)

st.set_page_config(page_title="Multi-Strategy Trading Dashboard", layout="wide")

STRATEGIES = ["SMA-Slope Pullback", "BOS/CHoCH Fibonacci", "School Run",
              "2-Candle Momentum", "Turnaround Monday", "Little RZY",
              "Psychological Levels", "NY Open 4th-Candle Breakout"]

STRATEGY_HELP = {
    "2-Candle Momentum": "Two consecutive same-direction candles, each with body/range above the threshold. Entry at the 2nd close, stop beyond the 1st candle, fixed RR target. No entries when the 2nd candle closes in the Asian session (UTC hours).",
    "Turnaround Monday": "Monday close < Friday close < Thursday close -> long at Monday close. Exits: stop loss at 1R, a target at RR x 1R (RR is adjustable; 1 = a 1:1 trade), and the original rule (first close above the prior day's high). Pick a variant (V1 = original rules). Works on daily bars; intraday data is aggregated. Set the stop to 'None' to run the original rules with no stop.",
    "Psychological Levels": "Round-number breakout (designed for 1H): a bar closing through a level (every 'spacing' price units) on the right side of the SMA, during London or New York hours, is entered at the close. Stop at the swing behind the break, target = RR x risk. Optional timed exit: at bar N a flat/losing trade exits, a winner has its stop moved to break-even. Backtested on gold only - the spacing for other instruments is a starting guess.",
    "NY Open 4th-Candle Breakout": "Designed for 5-minute candles. Marks the high/low of the Nth candle after the New York open (09:30 ET); a candle closing above/below it is an entry, an opposite signal offsets and reverses, positions are held to the session end (16:00 ET). Trades about 2-3 times per session, so spread matters a lot. Needs 5-minute data (Upload CSV resampled to 5m, or the 5m interval).",
    "Little RZY": "Pivot-based measured-move trend strategy (port of the Pine script): trend from the last two pivot highs/lows, Bollinger %B stretch filter, ATR stop buffer, target = nearer of the measured move and the R cap. Signals fill at the next bar open.",
}


# ===== SHARED HELPERS =====
def compute_metrics(trades):
    if trades is None or len(trades) == 0:
        return {"Trades": 0, "Wins": 0, "Losses": 0, "Win Rate": 0.0, "Average R": 0.0, "Total R": 0.0, "Profit Factor": 0.0, "Max Drawdown (R)": 0.0}
    wins = int((trades["R"] > 0).sum())
    losses = int((trades["R"] < 0).sum())
    total_r = float(trades["R"].sum())
    avg_r = float(trades["R"].mean())
    win_rate = float((trades["R"] > 0).mean())
    gross_profit = float(trades[trades["R"] > 0]["R"].sum())
    gross_loss = float(abs(trades[trades["R"] < 0]["R"].sum()))
    pf = gross_profit / gross_loss if gross_loss > 0 else 0.0
    eq = trades["Equity"]
    dd = eq - eq.cummax()
    max_dd = float(dd.min()) if len(dd) > 0 else 0.0
    return {"Trades": len(trades), "Wins": wins, "Losses": losses, "Win Rate": win_rate, "Average R": avg_r, "Total R": total_r, "Profit Factor": pf, "Max Drawdown (R)": max_dd}


def format_metrics_for_display(m):
    return pd.DataFrame({"Metric": list(m.keys()), "Value": [m["Trades"], m["Wins"], m["Losses"], f"{m['Win Rate']:.2%}", m["Average R"], m["Total R"], m["Profit Factor"], m["Max Drawdown (R)"]]})


def position_sizing(account, risk_pct, entry, stop):
    risk_amount = account * (risk_pct / 100.0)
    sd = abs(entry - stop)
    if sd == 0 or np.isnan(sd):
        return {"risk_amount": risk_amount, "units": 0, "notional": 0}
    units = risk_amount / sd
    return {"risk_amount": risk_amount, "units": units, "notional": units * entry}


# ===== STRATEGY A: SMA-SLOPE PULLBACK =====
PARAMS = {
    "Base Case": dict(SLOPE_THRESHOLD=0.00025, TOLERANCE_MULT=0.10, INVALIDATE_MULT=0.60, SL_BUFFER_MULT=0.10, MIN_PULLBACK_BARS=2, RR_TARGET=2.0, MIN_RISK_PRICE=0.0003, SMA_PERIOD=50, SLOPE_LOOKBACK=5, ATR_PERIOD=14, ENTRY_MODE="sma_reclaim", BREAKEVEN_AT_R=1.0),
    "Loose Filter": dict(SLOPE_THRESHOLD=0.00010, TOLERANCE_MULT=0.10, INVALIDATE_MULT=0.60, SL_BUFFER_MULT=0.10, MIN_PULLBACK_BARS=1, RR_TARGET=2.0, MIN_RISK_PRICE=0.0003, SMA_PERIOD=50, SLOPE_LOOKBACK=5, ATR_PERIOD=14, ENTRY_MODE="sma_reclaim", BREAKEVEN_AT_R=1.0),
}


def _prepare_sma_slope(df, p):
    df = df.copy()
    df["SMA"] = df["Close"].rolling(p["SMA_PERIOD"]).mean()
    df["SMA_Slope"] = df["SMA"].diff(p["SLOPE_LOOKBACK"])
    df["PrevClose"] = df["Close"].shift(1)
    df["TR"] = np.maximum(df["High"] - df["Low"], np.maximum(abs(df["High"] - df["PrevClose"]), abs(df["Low"] - df["PrevClose"])))
    df["ATR"] = df["TR"].rolling(p["ATR_PERIOD"]).mean()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def run_backtest_sma_slope(data, p):
    df = _prepare_sma_slope(data, p)
    state = "LOOKING"; trades = []
    swing_high = -np.inf; swing_low = np.inf; pull_extreme = np.nan; pullback_bars = 0
    entry = sl = tp = risk = 0; entry_time = None; direction = None
    for i in range(1, len(df)):
        row = df.iloc[i]; prev = df.iloc[i-1]
        c, h, l, sma, slope, atr = row["Close"], row["High"], row["Low"], row["SMA"], row["SMA_Slope"], row["ATR"]
        pc, psma = prev["Close"], prev["SMA"]
        if state == "IN_TRADE":
            if direction == "LONG":
                if l <= sl:
                    r = (sl - entry) / risk; trades.append([entry_time, row["Time"], "LONG", entry, sl, tp, sl, round(r, 2)]); state = "LOOKING"; continue
                elif h >= tp:
                    trades.append([entry_time, row["Time"], "LONG", entry, sl, tp, tp, p["RR_TARGET"]]); state = "LOOKING"; continue
                if h >= entry + (risk * p["BREAKEVEN_AT_R"]): sl = max(sl, entry)
            elif direction == "SHORT":
                if h >= sl:
                    r = (entry - sl) / risk; trades.append([entry_time, row["Time"], "SHORT", entry, sl, tp, sl, round(r, 2)]); state = "LOOKING"; continue
                elif l <= tp:
                    trades.append([entry_time, row["Time"], "SHORT", entry, sl, tp, tp, p["RR_TARGET"]]); state = "LOOKING"; continue
                if l <= entry - (risk * p["BREAKEVEN_AT_R"]): sl = min(sl, entry)
            continue
        if state == "LOOKING":
            if pc < psma and c > sma: state = "BULL_IMPULSE"; swing_high = h; swing_low = l
            elif pc > psma and c < sma: state = "BEAR_IMPULSE"; swing_high = h; swing_low = l
        elif state == "BULL_IMPULSE":
            swing_high = max(swing_high, h)
            if l <= sma:
                if slope >= p["SLOPE_THRESHOLD"]: state = "BULL_PULLBACK"; pull_extreme = l; pullback_bars = 1
                else: state = "LOOKING"
        elif state == "BULL_PULLBACK":
            pullback_bars += 1; pull_extreme = min(pull_extreme, l)
            if l < swing_low or slope < (p["SLOPE_THRESHOLD"] * p["INVALIDATE_MULT"]): state = "LOOKING"; continue
            if c > sma:
                if pullback_bars >= p["MIN_PULLBACK_BARS"]:
                    entry = c; raw_sl = pull_extreme - (atr * p["SL_BUFFER_MULT"]); risk = max(entry - raw_sl, p["MIN_RISK_PRICE"]); sl = entry - risk; tp = entry + (risk * p["RR_TARGET"]); direction = "LONG"; entry_time = row["Time"]; state = "IN_TRADE"
                else: state = "LOOKING"
        elif state == "BEAR_IMPULSE":
            swing_low = min(swing_low, l)
            if h >= sma:
                if slope <= -p["SLOPE_THRESHOLD"]: state = "BEAR_PULLBACK"; pull_extreme = h; pullback_bars = 1
                else: state = "LOOKING"
        elif state == "BEAR_PULLBACK":
            pullback_bars += 1; pull_extreme = max(pull_extreme, h)
            if h > swing_high or slope > -(p["SLOPE_THRESHOLD"] * p["INVALIDATE_MULT"]): state = "LOOKING"; continue
            if c < sma:
                if pullback_bars >= p["MIN_PULLBACK_BARS"]:
                    entry = c; raw_sl = pull_extreme + (atr * p["SL_BUFFER_MULT"]); risk = max(raw_sl - entry, p["MIN_RISK_PRICE"]); sl = entry + risk; tp = entry - (risk * p["RR_TARGET"]); direction = "SHORT"; entry_time = row["Time"]; state = "IN_TRADE"
                else: state = "LOOKING"
    cols = ["Entry Time", "Exit Time", "Direction", "Entry", "Stop", "Target", "Exit", "R"]
    td = pd.DataFrame(trades, columns=cols)
    if not td.empty: td["Equity"] = td["R"].cumsum()
    return td


def compute_signal_sma_slope(data, p):
    df = _prepare_sma_slope(data, p)
    state = "LOOKING"; swing_high = -np.inf; swing_low = np.inf; pull_extreme = np.nan; pullback_bars = 0
    entry = sl = tp = risk = 0; direction = None
    for i in range(1, len(df)):
        row = df.iloc[i]; prev = df.iloc[i-1]
        c, h, l, sma, slope, atr = row["Close"], row["High"], row["Low"], row["SMA"], row["SMA_Slope"], row["ATR"]
        pc, psma = prev["Close"], prev["SMA"]
        if state == "IN_TRADE":
            if direction == "LONG":
                if l <= sl or h >= tp: state = "LOOKING"; continue
                if h >= entry + (risk * p["BREAKEVEN_AT_R"]): sl = max(sl, entry)
            elif direction == "SHORT":
                if h >= sl or l <= tp: state = "LOOKING"; continue
                if l <= entry - (risk * p["BREAKEVEN_AT_R"]): sl = min(sl, entry)
            continue
        if state == "LOOKING":
            if pc < psma and c > sma: state = "BULL_IMPULSE"; swing_high = h; swing_low = l
            elif pc > psma and c < sma: state = "BEAR_IMPULSE"; swing_high = h; swing_low = l
        elif state == "BULL_IMPULSE":
            swing_high = max(swing_high, h)
            if l <= sma:
                if slope >= p["SLOPE_THRESHOLD"]: state = "BULL_PULLBACK"; pull_extreme = l; pullback_bars = 1
                else: state = "LOOKING"
        elif state == "BULL_PULLBACK":
            pullback_bars += 1; pull_extreme = min(pull_extreme, l)
            if l < swing_low or slope < (p["SLOPE_THRESHOLD"] * p["INVALIDATE_MULT"]): state = "LOOKING"; continue
            if c > sma:
                if pullback_bars >= p["MIN_PULLBACK_BARS"]:
                    entry = c; raw_sl = pull_extreme - (atr * p["SL_BUFFER_MULT"]); risk = max(entry - raw_sl, p["MIN_RISK_PRICE"]); sl = entry - risk; tp = entry + (risk * p["RR_TARGET"]); direction = "LONG"; state = "IN_TRADE"
                else: state = "LOOKING"
        elif state == "BEAR_IMPULSE":
            swing_low = min(swing_low, l)
            if h >= sma:
                if slope <= -p["SLOPE_THRESHOLD"]: state = "BEAR_PULLBACK"; pull_extreme = h; pullback_bars = 1
                else: state = "LOOKING"
        elif state == "BEAR_PULLBACK":
            pullback_bars += 1; pull_extreme = max(pull_extreme, h)
            if h > swing_high or slope > -(p["SLOPE_THRESHOLD"] * p["INVALIDATE_MULT"]): state = "LOOKING"; continue
            if c < sma:
                if pullback_bars >= p["MIN_PULLBACK_BARS"]:
                    entry = c; raw_sl = pull_extreme + (atr * p["SL_BUFFER_MULT"]); risk = max(raw_sl - entry, p["MIN_RISK_PRICE"]); sl = entry + risk; tp = entry - (risk * p["RR_TARGET"]); direction = "SHORT"; state = "IN_TRADE"
                else: state = "LOOKING"
    sig = "WAIT"
    if state == "IN_TRADE": sig = "LONG" if direction == "LONG" else "SHORT"
    cp = df.iloc[-1]["Close"]
    return {"state": state, "signal": sig, "current_price": cp, "sma": df.iloc[-1]["SMA"], "entry": entry, "stop": sl, "target": tp}


# ===== STRATEGY B: BOS/CHoCH FIBONACCI =====
def find_swing_points(data, window=10):
    highs = []; lows = []
    for i in range(window, len(data) - window):
        if data["High"].iloc[i] == data["High"].iloc[i-window:i+window+1].max():
            highs.append({"index": i, "price": data["High"].iloc[i], "time": data["Time"].iloc[i]})
        if data["Low"].iloc[i] == data["Low"].iloc[i-window:i+window+1].min():
            lows.append({"index": i, "price": data["Low"].iloc[i], "time": data["Time"].iloc[i]})
    return highs, lows


def calculate_fibonacci_levels(high_price, low_price):
    diff = high_price - low_price
    return {"0%": low_price, "23.6%": low_price + 0.236*diff, "38.2%": low_price + 0.382*diff, "50%": low_price + 0.5*diff, "61.8%": low_price + 0.618*diff, "78.6%": low_price + 0.786*diff, "100%": high_price, "161.8%": high_price + 0.618*diff}


def run_backtest_fib(data, window=10):
    df = data.copy().reset_index(drop=True)
    if len(df) < window * 2 + 20: return pd.DataFrame()
    swh, swl = find_swing_points(df, window)
    trades = []
    for h in swh:
        for l in swl:
            if h["price"] <= l["price"]: continue
            if h["index"] < l["index"]: continue
            recent_idx = max(h["index"], l["index"])
            if recent_idx + 20 >= len(df): continue
            fib = calculate_fibonacci_levels(h["price"], l["price"])
            recent = df.iloc[recent_idx:recent_idx+20]
            setup_type = None
            if recent["Close"].max() > h["price"]: setup_type = "BOS"
            elif recent["Close"].min() < l["price"] and recent["Close"].iloc[-1] > fib["38.2%"]: setup_type = "CHoCH"
            if setup_type is None: continue
            entry = fib["61.8%"] if setup_type == "BOS" else fib["78.6%"]
            stop = fib["0%"]
            target = fib["161.8%"]
            direction = "LONG"
            risk = abs(entry - stop)
            if risk <= 0: continue
            # scan forward for outcome
            exit_price = None; exit_time = None; exit_r = 0
            for j in range(recent_idx, len(df)):
                row = df.iloc[j]
                if direction == "LONG":
                    if row["Low"] <= stop: exit_price = stop; exit_time = row["Time"]; exit_r = (stop - entry) / risk; break
                    if row["High"] >= target: exit_price = target; exit_time = row["Time"]; exit_r = (target - entry) / risk; break
            if exit_price is None: continue
            trades.append([df.iloc[recent_idx]["Time"], exit_time, direction, entry, stop, target, exit_price, round(exit_r, 2)])
    cols = ["Entry Time", "Exit Time", "Direction", "Entry", "Stop", "Target", "Exit", "R"]
    td = pd.DataFrame(trades, columns=cols)
    if not td.empty: td["Equity"] = td["R"].cumsum()
    return td


def compute_signal_fib(data, window=10):
    df = data.copy().reset_index(drop=True)
    if len(df) < window * 2 + 20:
        return {"signal": "WAIT", "current_price": data.iloc[-1]["Close"] if len(data) else None, "entry": np.nan, "stop": np.nan, "target": np.nan}
    swh, swl = find_swing_points(df, window)
    if not swh or not swl: return {"signal": "WAIT", "current_price": df.iloc[-1]["Close"], "entry": np.nan, "stop": np.nan, "target": np.nan}
    latest_high = max(swh, key=lambda x: x["index"])
    latest_low = max(swl, key=lambda x: x["index"])
    fib = calculate_fibonacci_levels(latest_high["price"], latest_low["price"])
    cp = df.iloc[-1]["Close"]
    sig = "WAIT"; entry = np.nan; stop = np.nan; target = np.nan
    if cp > fib["61.8%"]: sig = "LONG"; entry = fib["61.8%"]; stop = fib["0%"]; target = fib["161.8%"]
    elif cp > fib["38.2%"]: sig = "CHoCH"; entry = fib["78.6%"]; stop = fib["0%"]; target = fib["161.8%"]
    return {"signal": sig, "current_price": cp, "entry": entry, "stop": stop, "target": target}


# ===== STRATEGY C: SCHOOL RUN =====
def run_backtest_school_run(data, rr_target=2.0, buffer=0.0002):
    df = data.copy().reset_index(drop=True)
    if len(df) == 0: return pd.DataFrame()
    df["Day"] = df["Time"].dt.date
    trades = []
    for day, g in df.groupby("Day"):
        g = g.reset_index(drop=True)
        if len(g) < 3: continue
        signal_bar = g.iloc[1]  # 2nd candle as signal bar
        buy = signal_bar["High"] + buffer
        sell = signal_bar["Low"] - buffer
        sig_high = signal_bar["High"]; sig_low = signal_bar["Low"]
        entry_time = signal_bar["Time"]
        # LONG trigger
        for j in range(2, len(g)):
            row = g.iloc[j]
            if row["High"] >= buy:
                entry = buy; stop = sig_low; risk = abs(entry - stop)
                if risk <= 0: continue
                target = entry + risk * rr_target
                direction = "LONG"; exit_price = None; exit_time = None; exit_r = 0
                for k in range(j, len(g)):
                    r2 = g.iloc[k]
                    if direction == "LONG":
                        if r2["Low"] <= stop: exit_price = stop; exit_time = r2["Time"]; exit_r = (stop - entry) / risk; break
                        if r2["High"] >= target: exit_price = target; exit_time = r2["Time"]; exit_r = (target - entry) / risk; break
                if exit_price is not None:
                    trades.append([entry_time, exit_time, direction, entry, stop, target, exit_price, round(exit_r, 2)])
                break
            if row["Low"] <= sell:
                entry = sell; stop = sig_high; risk = abs(entry - stop)
                if risk <= 0: continue
                target = entry - risk * rr_target
                direction = "SHORT"; exit_price = None; exit_time = None; exit_r = 0
                for k in range(j, len(g)):
                    r2 = g.iloc[k]
                    if direction == "SHORT":
                        if r2["High"] >= stop: exit_price = stop; exit_time = r2["Time"]; exit_r = (entry - stop) / risk; break
                        if r2["Low"] <= target: exit_price = target; exit_time = r2["Time"]; exit_r = (entry - target) / risk; break
                if exit_price is not None:
                    trades.append([entry_time, exit_time, direction, entry, stop, target, exit_price, round(exit_r, 2)])
                break
    cols = ["Entry Time", "Exit Time", "Direction", "Entry", "Stop", "Target", "Exit", "R"]
    td = pd.DataFrame(trades, columns=cols)
    if not td.empty: td["Equity"] = td["R"].cumsum()
    return td


def compute_signal_school_run(data, rr_target=2.0, buffer=0.0002):
    df = data.copy().reset_index(drop=True)
    if len(df) == 0: return {"signal": "WAIT", "current_price": None, "entry": np.nan, "stop": np.nan, "target": np.nan}
    today = df.iloc[-1]["Time"].date()
    g = df[df["Time"].dt.date == today]
    if len(g) < 2: return {"signal": "WAIT", "current_price": df.iloc[-1]["Close"], "entry": np.nan, "stop": np.nan, "target": np.nan}
    g = g.reset_index(drop=True)
    signal_bar = g.iloc[1]
    buy = signal_bar["High"] + buffer; sell = signal_bar["Low"] - buffer
    cp = df.iloc[-1]["Close"]
    sig = "WAIT"; entry = np.nan; stop = np.nan; target = np.nan
    if cp > buy:
        sig = "LONG"; entry = buy; stop = signal_bar["Low"]; target = entry + abs(entry - stop) * rr_target
    elif cp < sell:
        sig = "SHORT"; entry = sell; stop = signal_bar["High"]; target = entry - abs(entry - stop) * rr_target
    return {"signal": sig, "current_price": cp, "entry": entry, "stop": stop, "target": target}


# ===== STRATEGIES D-F: 2-CANDLE MOMENTUM / TURNAROUND MONDAY / LITTLE RZY =====
# R-multiple conventions:
#  * 2-Candle Momentum and Little RZY have a real stop: R = result / initial stop distance.
#  * Turnaround Monday has NO stop in its rules, so 1R is defined as `risk_unit_pct` % of the entry
#    price (default 1%): R = return% / risk_unit_pct.
NAN = float("nan")
TRADE_COLS = ["Entry Time", "Exit Time", "Direction", "Entry", "Stop", "Target", "Exit", "R"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _finish(rows, extra_cols=None):
    cols = TRADE_COLS + (extra_cols or [])
    td = pd.DataFrame(rows, columns=cols)
    if not td.empty:
        td.insert(td.columns.get_loc("R") + 1, "Equity", td["R"].cumsum())
    else:
        td = pd.DataFrame(columns=TRADE_COLS + ["Equity"] + (extra_cols or []))
    return td


def _as_utc(times: pd.Series) -> pd.Series:
    t = pd.to_datetime(times)
    if t.dt.tz is None:
        return t.dt.tz_localize("UTC")
    return t.dt.tz_convert("UTC")


def _bar_delta(times: pd.Series) -> pd.Timedelta:
    d = pd.to_datetime(times).diff().dropna()
    if d.empty:
        return pd.Timedelta(minutes=1)
    return d.median()


def _in_window(hour_float, start, end):
    """True if hour_float lies in [start, end) (wraps past midnight when start > end)."""
    if start == end:
        return np.zeros_like(hour_float, dtype=bool)
    if start < end:
        return (hour_float >= start) & (hour_float < end)
    return (hour_float >= start) | (hour_float < end)


def _empty_signal(price=None, note=""):
    return {"signal": "WAIT", "current_price": price, "entry": NAN, "stop": NAN, "target": NAN, "note": note}


# ============================================================================
# 1. TWO-CANDLE MOMENTUM
# ============================================================================
def _two_candle_arrays(data, body_ratio, asian_start, asian_end, skip_asian, max_gap_mult):
    df = data.reset_index(drop=True)
    o = df["Open"].to_numpy(float); h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float); c = df["Close"].to_numpy(float)
    bar = _bar_delta(df["Time"])
    rng = h - l
    br = np.where(rng > 0, np.abs(c - o) / np.where(rng > 0, rng, 1), 0.0)
    d = np.where((c > o) & (br >= body_ratio), 1, np.where((c < o) & (br >= body_ratio), -1, 0))
    t = pd.to_datetime(df["Time"])
    contiguous = np.r_[False, (t.diff().dropna() <= bar * max_gap_mult).to_numpy()]
    close_utc = _as_utc(df["Time"]) + bar
    hour = (close_utc.dt.hour + close_utc.dt.minute / 60.0).to_numpy()
    asian = _in_window(hour, asian_start, asian_end) if skip_asian else np.zeros(len(df), dtype=bool)
    return df, o, h, l, c, d, contiguous, asian, bar


def run_backtest_two_candle(data, body_ratio=0.60, rr=1.5, skip_asian=True, asian_start=0, asian_end=9,
                            max_gap_mult=1.5):
    """Two consecutive same-direction candles with body/range >= body_ratio.
    Entry at the close of the 2nd candle (must close outside the Asian window, UTC hours),
    SL beyond the 1st candle, TP = rr x risk. One trade at a time.
    If SL and TP are both touched in one candle, SL is assumed first."""
    df, o, h, l, c, d, contig, asian, bar = _two_candle_arrays(data, body_ratio, asian_start, asian_end, skip_asian, max_gap_mult)
    n = len(df); times = pd.to_datetime(df["Time"]).to_numpy()
    rows = []; i = 1
    while i < n:
        if d[i] != 0 and d[i] == d[i - 1] and contig[i] and not asian[i]:
            dr = int(d[i]); entry = c[i]
            sl = l[i - 1] if dr == 1 else h[i - 1]
            risk = (entry - sl) * dr
            if risk > 0:
                tp = entry + dr * risk * rr
                et = pd.Timestamp(times[i]) + bar
                exit_idx = None; exit_px = None; r = None
                for j in range(i + 1, n):
                    hit_sl = (l[j] <= sl) if dr == 1 else (h[j] >= sl)
                    hit_tp = (h[j] >= tp) if dr == 1 else (l[j] <= tp)
                    if hit_sl:
                        exit_idx, exit_px, r = j, sl, -1.0; break
                    if hit_tp:
                        exit_idx, exit_px, r = j, tp, float(rr); break
                if exit_idx is None:
                    exit_idx = n - 1; exit_px = c[n - 1]; r = (exit_px - entry) * dr / risk
                rows.append([et, pd.Timestamp(times[exit_idx]) + bar, "LONG" if dr == 1 else "SHORT",
                             entry, sl, tp, exit_px, round(float(r), 2)])
                i = exit_idx + 1
                continue
        i += 1
    return _finish(rows)


def compute_signal_two_candle(data, body_ratio=0.60, rr=1.5, skip_asian=True, asian_start=0, asian_end=9,
                              max_gap_mult=1.5):
    df, o, h, l, c, d, contig, asian, bar = _two_candle_arrays(data, body_ratio, asian_start, asian_end, skip_asian, max_gap_mult)
    n = len(df)
    if n < 3:
        return _empty_signal(c[-1] if n else None)
    i = n - 1
    if d[i] != 0 and d[i] == d[i - 1] and contig[i]:
        if asian[i]:
            return _empty_signal(c[i], "Pattern present but the entry candle closed inside the Asian session - skipped.")
        dr = int(d[i]); entry = c[i]; sl = l[i - 1] if dr == 1 else h[i - 1]
        risk = (entry - sl) * dr
        if risk > 0:
            return {"signal": "LONG" if dr == 1 else "SHORT", "current_price": c[i], "entry": entry, "stop": sl,
                    "target": entry + dr * risk * rr, "note": "Two strong candles just closed."}
    return _empty_signal(c[i])


# ============================================================================
# 2. TURNAROUND MONDAY  (presets V1..V8)
# ============================================================================
MONDAY_PRESETS = {
    "V1 Original (long only, no stops)":            dict(time_stop_days=0, be_pct=0.0, use_sma=False, allow_shorts=False),
    "V2 + 5-day time stop (if in loss)":            dict(time_stop_days=5, be_pct=0.0, use_sma=False, allow_shorts=False),
    "V3 + break-even at +1%":                       dict(time_stop_days=0, be_pct=1.0, use_sma=False, allow_shorts=False),
    "V4 + time stop + break-even":                  dict(time_stop_days=5, be_pct=1.0, use_sma=False, allow_shorts=False),
    "V5 Weekly-SMA filter, long only":              dict(time_stop_days=0, be_pct=0.0, use_sma=True, allow_shorts=False),
    "V6 Weekly-SMA filter, long above / short below": dict(time_stop_days=0, be_pct=0.0, use_sma=True, allow_shorts=True),
    "V7 V5 + time stop + break-even":               dict(time_stop_days=5, be_pct=1.0, use_sma=True, allow_shorts=False),
    "V8 V6 + time stop + break-even":               dict(time_stop_days=5, be_pct=1.0, use_sma=True, allow_shorts=True),
}


def to_daily(data, rollover_utc_hour=22, min_bar_frac=0.25):
    """Aggregate any OHLC data to daily bars.
    Intraday data: the trading day rolls at `rollover_utc_hour` UTC (22 = Sunday evening FX/gold/index
    open belongs to Monday). Days with fewer than min_bar_frac x median bars are dropped (holiday stubs).
    Daily data: used as is."""
    df = data.copy().reset_index(drop=True)
    df["Time"] = pd.to_datetime(df["Time"])
    if len(df) < 2:
        return pd.DataFrame(columns=["Day", "Time", "Open", "High", "Low", "Close", "wd"])
    intraday = _bar_delta(df["Time"]) < pd.Timedelta(hours=20)
    if intraday:
        shifted = _as_utc(df["Time"]) + pd.Timedelta(hours=24 - rollover_utc_hour)
        df["Day"] = shifted.dt.tz_localize(None).dt.normalize()
        g = df.groupby("Day").agg(Time=("Time", "last"), Open=("Open", "first"), High=("High", "max"),
                                  Low=("Low", "min"), Close=("Close", "last"), bars=("Close", "size")).reset_index()
        g = g[g["bars"] >= min_bar_frac * g["bars"].median()].drop(columns="bars")
    else:
        t = df["Time"].dt.tz_localize(None) if df["Time"].dt.tz is not None else df["Time"]
        df["Day"] = t.dt.normalize()
        g = df.groupby("Day").agg(Time=("Time", "last"), Open=("Open", "first"), High=("High", "max"),
                                  Low=("Low", "min"), Close=("Close", "last")).reset_index()
    g = g[g["Day"].dt.dayofweek < 5].reset_index(drop=True)   # drop stray weekend bars
    g["wd"] = g["Day"].dt.dayofweek
    return g


def _weekly_sma_map(v, sma_weeks):
    wk = v["Day"] - pd.to_timedelta(v["wd"], unit="D")
    weekly = v.groupby(wk)["Close"].last()
    prior = weekly.rolling(sma_weeks).mean().shift(1)     # SMA through the previous completed week
    return wk, prior.to_dict()


def _monday_setup(v, i, use_sma, allow_shorts, wk, smamap):
    """Return +1 / -1 / 0 for a Monday signal at daily row i (uses closes of rows i, i-1, i-2)."""
    if i < 2 or v["wd"][i] != 0 or v["wd"][i - 1] != 4 or v["wd"][i - 2] != 3:
        return 0, NAN
    m, f, th = v["Close"][i], v["Close"][i - 1], v["Close"][i - 2]
    up = m < f and f < th
    dn = m > f and f > th
    if not use_sma:
        return (1 if up else 0), NAN
    sma = smamap.get(wk[i], NAN)
    if sma != sma:
        return 0, NAN
    if up and m > sma:
        return 1, sma
    if dn and allow_shorts and m < sma:
        return -1, sma
    return 0, sma


STOP_MODES = {
    "Fixed % of price (1R)": "fixed",
    "Monday low / high": "range",
    "ATR multiple": "atr",
    "None (original rules)": "none",
}


def _daily_atr(v, length=14):
    pc = v["Close"].shift(1)
    tr = pd.concat([v["High"] - v["Low"], (v["High"] - pc).abs(), (v["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(length).mean().to_numpy()


def _monday_risk(stop_mode, d, ent, low_i, high_i, atr_i, ru, atr_mult):
    """Initial stop distance (price units) for a Monday entry, or NaN if it cannot be computed."""
    if stop_mode == "fixed":
        return ru * ent
    if stop_mode == "range":                       # stop beyond Monday's low (long) / high (short)
        raw = (ent - low_i) if d == 1 else (high_i - ent)
        return max(raw, 0.25 * ru * ent)           # floor: avoids microscopic stops on tiny-range days
    if stop_mode == "atr":
        return atr_mult * atr_i if atr_i == atr_i else NAN
    return NAN


def run_backtest_monday(data, time_stop_days=0, be_pct=0.0, use_sma=False, allow_shorts=False,
                        sma_weeks=200, risk_unit_pct=1.0, rollover_utc_hour=22,
                        stop_mode="none", rr_target=0.0, atr_mult=1.0, atr_len=14, use_close_exit=True):
    """Turnaround Monday. Long: Mon<Fri<Thu closes -> buy Monday close.
    Exits (checked from Tuesday, in this order each day):
      1. stop loss (initial stop = 1R; moves to entry once the break-even trigger has been hit on an earlier day)
      2. target = entry + rr_target x 1R   (rr_target = 0 -> no target)
      3. original rule: close above the prior day's high (shorts: below the prior day's low) [use_close_exit]
      4. time stop: from day N, exit at the close if in loss
    stop_mode: 'none' | 'fixed' (1R = risk_unit_pct % of price) | 'range' (Monday low/high) | 'atr' (atr_mult x daily ATR).
    If a daily bar touches both stop and target the stop is assumed first; gaps fill at the open.
    R = result / initial stop distance. With stop_mode='none' there is no real stop, so
    R = return% / risk_unit_pct instead."""
    v = to_daily(data, rollover_utc_hour)
    n = len(v)
    extra = ["Return %", "Exit Reason", "Days Held"]
    if n < 5:
        return _finish([], extra)
    wk, smamap = _weekly_sma_map(v, sma_weeks)
    O, H, L, C = (v[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ATR = _daily_atr(v, atr_len) if stop_mode == "atr" else np.full(n, NAN)
    ru = risk_unit_pct / 100.0
    rows = []; i = 2
    while i < n:
        d, sma = _monday_setup(v, i, use_sma, allow_shorts, wk, smamap)
        if d == 0:
            i += 1; continue
        ent = C[i]
        risk = _monday_risk(stop_mode, d, ent, L[i], H[i], ATR[i], ru, atr_mult)
        if stop_mode != "none" and not (risk == risk and risk > 0):
            i += 1; continue                       # stop distance not computable (e.g. ATR warm-up)
        stop_px = ent - d * risk if stop_mode != "none" else NAN
        tp = ent + d * risk * rr_target if (stop_mode != "none" and rr_target > 0) else NAN
        armed = False; ex = None
        for j in range(i + 1, n):
            k = j - i
            s_eff = stop_px                        # effective stop today
            if armed:
                s_eff = ent if s_eff != s_eff else (max(s_eff, ent) if d == 1 else min(s_eff, ent))
            if s_eff == s_eff and ((d == 1 and L[j] <= s_eff) or (d == -1 and H[j] >= s_eff)):
                ex = (min(O[j], s_eff) if d == 1 else max(O[j], s_eff), "Break-even stop" if armed else "Stop loss"); break
            if tp == tp and ((d == 1 and H[j] >= tp) or (d == -1 and L[j] <= tp)):
                ex = (max(O[j], tp) if d == 1 else min(O[j], tp), "Target"); break
            if use_close_exit and ((d == 1 and C[j] > H[j - 1]) or (d == -1 and C[j] < L[j - 1])):
                ex = (C[j], "Close beyond prior-day extreme"); break
            if time_stop_days and k >= time_stop_days and ((d == 1 and C[j] < ent) or (d == -1 and C[j] > ent)):
                ex = (C[j], f"{time_stop_days}-day time stop (in loss)"); break
            if be_pct and ((d == 1 and H[j] >= ent * (1 + be_pct / 100)) or (d == -1 and L[j] <= ent * (1 - be_pct / 100))):
                armed = True
        if ex is None:
            j = n - 1; ex = (C[j], "Open at end of data")
        px, why = ex
        ret = (px - ent) / ent * d
        r_mult = (px - ent) * d / risk if stop_mode != "none" else ret / ru
        rows.append([v["Time"][i], v["Time"][j], "LONG" if d == 1 else "SHORT", ent, stop_px, tp, px,
                     round(r_mult, 3), round(ret * 100, 3), why, j - i])
        i = j + 1
    return _finish(rows, extra)


def compute_signal_monday(data, use_sma=False, allow_shorts=False, sma_weeks=200, risk_unit_pct=1.0,
                          rollover_utc_hour=22, stop_mode="none", rr_target=0.0, atr_mult=1.0, atr_len=14, **_ignored):
    """Signal on the latest daily bar (only Mondays can fire). Entry = Monday close.
    With a stop mode set, stop/target are the real levels (target = entry + RR x risk, or the exit trigger
    level if RR = 0). With stop_mode='none' the stop is only a sizing reference at the risk unit."""
    v = to_daily(data, rollover_utc_hour)
    if len(v) < 5:
        return _empty_signal(None, "Not enough daily data.")
    wk, smamap = _weekly_sma_map(v, sma_weeks)
    i = len(v) - 1
    price = float(v["Close"][i])
    d, sma = _monday_setup(v, i, use_sma, allow_shorts, wk, smamap)
    note = ""
    if use_sma and v["wd"][i] == 0 and sma != sma:
        note = f"Need {sma_weeks} weeks of history for the SMA filter."
    if d == 0:
        return _empty_signal(price, note or ("Last bar is not a qualifying Monday." if v["wd"][i] != 0 else "Monday pattern not met."))
    ru = risk_unit_pct / 100.0
    if stop_mode == "none":
        stop = price * (1 - ru) if d == 1 else price * (1 + ru)
        target = float(v["High"][i]) if d == 1 else float(v["Low"][i])
        msg = "Entry at Monday close. Target = exit trigger level (close beyond it). Stop is a sizing reference only (no stop in the original rules)."
    else:
        atr_i = _daily_atr(v, atr_len)[i] if stop_mode == "atr" else NAN
        risk = _monday_risk(stop_mode, d, price, float(v["Low"][i]), float(v["High"][i]), atr_i, ru, atr_mult)
        if not (risk == risk and risk > 0):
            return _empty_signal(price, "Stop distance not available yet (ATR warm-up).")
        stop = price - d * risk
        target = price + d * risk * rr_target if rr_target > 0 else (float(v["High"][i]) if d == 1 else float(v["Low"][i]))
        msg = "Entry at Monday close with stop at 1R" + (f" and target at {rr_target:g}R." if rr_target > 0 else "; target = original exit trigger level.")
    return {"signal": "LONG" if d == 1 else "SHORT", "current_price": price, "entry": price, "stop": stop,
            "target": target, "note": msg}


# ============================================================================
# 3. LITTLE RZY  (port of the Pine script)
# ============================================================================
def _rzy_indicators(df, bb_len, bb_mult, atr_len, pl, pr):
    c, h, l = df["Close"], df["High"], df["Low"]
    mid = c.rolling(bb_len).mean(); sd = c.rolling(bb_len).std(ddof=0)
    up = mid + bb_mult * sd; lo = mid - bb_mult * sd
    pctb = ((c - lo) / (up - lo)).to_numpy()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).to_numpy().copy()
    tr[0] = (h - l).iloc[0]
    n = len(df); atr = np.full(n, NAN)
    if n > atr_len:
        atr[atr_len - 1] = tr[:atr_len].mean()
        for i in range(atr_len, n):
            atr[i] = (atr[i - 1] * (atr_len - 1) + tr[i]) / atr_len
    hv = h.to_numpy(float); lv = l.to_numpy(float)
    hs = h.rolling(pl).max().shift(1).to_numpy(); hr = h[::-1].rolling(pr).max().shift(1)[::-1].to_numpy()
    ls = l.rolling(pl).min().shift(1).to_numpy(); lr = l[::-1].rolling(pr).min().shift(1)[::-1].to_numpy()
    phc = np.where((hv > hs) & (hv >= hr), hv, NAN)
    plc = np.where((lv < ls) & (lv <= lr), lv, NAN)
    ph = np.full(n, NAN); pl_ = np.full(n, NAN)
    ph[pr:] = phc[:n - pr]; pl_[pr:] = plc[:n - pr]      # pivot value appears on its confirmation bar
    return pctb, atr, ph, pl_


def _rzy_core(data, pivot_left=5, pivot_right=5, max_age=3, bb_len=20, bb_mult=2.0, use_bb=True, stretch=0.7,
              stop_buf=0.25, r_cap=3.0, atr_len=14, longs=True, shorts=True, exhaust_mode="bars"):
    df = data.reset_index(drop=True)
    o = df["Open"].to_numpy(float); h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float); c = df["Close"].to_numpy(float)
    t = pd.to_datetime(df["Time"]).to_numpy(); n = len(df)
    pctb, atr, PH, PL = _rzy_indicators(df, bb_len, bb_mult, atr_len, pivot_left, pivot_right)
    lastPH = lastPL = prevPH = prevPL = NAN
    lastPHbar = lastPLbar = -1
    rzy = 0; wasDown = wasUp = False; regS = regL = -1
    pos = 0; ent = 0.0; stop = lim = stop0 = lim0 = 0.0; entbar = 0; risk0 = 0.0
    pend = None; rows = []; prevPLx = NAN; state = "none"

    def close_trade(i, price, why):
        nonlocal pos
        r = (price - ent) * pos / risk0 if risk0 > 0 else NAN
        rows.append([pd.Timestamp(t[entbar]), pd.Timestamp(t[i]), "LONG" if pos == 1 else "SHORT", ent, stop0, lim0,
                     price, round(float(r), 3), why, i - entbar])
        pos = 0

    for i in range(n):
        if pend is not None:                       # signal from previous bar fills at this open
            dd, S, T_ = pend; pend = None
            if pos == dd:
                stop, lim = S, T_                  # entry ignored (pyramiding 0); exit levels refreshed
            else:
                if pos == -dd:
                    close_trade(i, o[i], "Reversal")
                pos = dd; ent = o[i]; entbar = i; stop = stop0 = S; lim = lim0 = T_; risk0 = abs(ent - S)
        if pos != 0:                               # manage stop / limit on this bar (incl. the entry bar)
            O, H, L = o[i], h[i], l[i]
            if pos == -1:
                if O >= stop: close_trade(i, O, "Stop (gap)")
                elif O <= lim: close_trade(i, O, "Target (gap)")
                else:
                    hs, hl = H >= stop, L <= lim
                    if hs and hl: close_trade(i, stop, "Stop") if (H - O) < (O - L) else close_trade(i, lim, "Target")
                    elif hs: close_trade(i, stop, "Stop")
                    elif hl: close_trade(i, lim, "Target")
            else:
                if O <= stop: close_trade(i, O, "Stop (gap)")
                elif O >= lim: close_trade(i, O, "Target (gap)")
                else:
                    hs, hl = L <= stop, H >= lim
                    if hs and hl: close_trade(i, stop, "Stop") if (O - L) < (H - O) else close_trade(i, lim, "Target")
                    elif hs: close_trade(i, stop, "Stop")
                    elif hl: close_trade(i, lim, "Target")
        # --- state update at the close of bar i
        if PH[i] == PH[i]: prevPH = lastPH; lastPH = PH[i]; lastPHbar = i - pivot_right
        if PL[i] == PL[i]: prevPL = lastPL; lastPL = PL[i]; lastPLbar = i - pivot_right
        ok = lastPH == lastPH and prevPH == prevPH and lastPL == lastPL and prevPL == prevPL
        isDown = ok and lastPH < prevPH and lastPL < prevPL
        isUp = ok and lastPH > prevPH and lastPL > prevPL
        if exhaust_mode == "bars":                 # Pine exactly as written: counter grows every bar
            if isDown: rzy = rzy + 1 if wasDown else 1; wasDown = True; wasUp = False
            elif isUp: rzy = rzy + 1 if wasUp else 1; wasUp = True; wasDown = False
        else:                                      # "swings": count distinct new swing structures per trend
            if isDown:
                if not wasDown: rzy = 0
                wasDown = True; wasUp = False
                if lastPHbar != regS: rzy += 1; regS = lastPHbar
            elif isUp:
                if not wasUp: rzy = 0
                wasUp = True; wasDown = False
                if lastPLbar != regL: rzy += 1; regL = lastPLbar
        state = "DOWNTREND" if isDown else ("UPTREND" if isUp else "none")
        exhausted = rzy > max_age
        a = atr[i]; pb = pctb[i]
        if a == a and pb == pb and i > 0:
            bbS = (not use_bb) or pb >= 0.5 + stretch * 0.5
            bbL = (not use_bb) or pb <= 0.5 - stretch * 0.5
            if shorts and isDown and not exhausted and bbS and c[i] < lastPH and c[i - 1] >= lastPH:
                cu = (lastPL == lastPL and prevPLx == prevPLx and c[i] < lastPL and c[i - 1] >= prevPLx)
                if not cu:
                    S = lastPH + a * stop_buf; rd = S - c[i]; raw = lastPL - (lastPH - lastPL)
                    T_ = max(c[i] - rd * r_cap, raw) if r_cap > 0 else raw
                    pend = (-1, S, T_)
            elif longs and isUp and not exhausted and bbL and c[i] > lastPL and c[i - 1] <= lastPL:
                S = lastPL - a * stop_buf; rd = c[i] - S; raw = lastPH + (lastPH - lastPL)
                T_ = min(c[i] + rd * r_cap, raw) if r_cap > 0 else raw
                pend = (1, S, T_)
        prevPLx = lastPL
    if pos != 0:
        close_trade(n - 1, c[n - 1], "Open at end of data")
    return rows, pend, state, exhausted, (c[-1] if n else None)


RZY_EXTRA = ["Exit Reason", "Bars Held"]


def run_backtest_rzy(data, **kw):
    """Little RZY backtest. Signals fire on bar close and fill at the NEXT bar open (TradingView default).
    R is gross of commission; stop/target are the levels set at the fill."""
    rows, *_ = _rzy_core(data, **kw)
    return _finish(rows, RZY_EXTRA)


def compute_signal_rzy(data, **kw):
    rows, pend, state, exhausted, price = _rzy_core(data, **kw)
    if pend is None:
        return _empty_signal(price, f"Trend state: {state}{' (exhausted)' if exhausted else ''}.")
    d, S, T_ = pend
    return {"signal": "LONG" if d == 1 else "SHORT", "current_price": price, "entry": price, "stop": S, "target": T_,
            "note": "Signal formed on the latest closed bar; the order would fill at the next open."}


# ============================================================================
# 4. PSYCHOLOGICAL LEVELS (round-number breakout, designed for 1H)
# ============================================================================
# Levels every `spacing` price units. A bar CLOSING through a level (previous close on the other side) with the close on the
# right side of the SMA, during London or New York hours, is a signal in the break direction. Entry at that close.
# Stop at the latest confirmed swing (pivot with `sw` bars each side) behind the break; target = RR x risk.
# Optional timed exit: at the close of bar N after entry, a flat/losing trade exits, a winning trade has its stop moved to
# break-even and runs to target.
PSY_SPACING = {"XAUUSD": 100.0, "US30": 1000.0, "NAS100": 500.0, "SP500": 100.0,
               "EURUSD": 0.01, "GBPUSD": 0.01, "AUDUSD": 0.01, "USDJPY": 1.0}
PSY_EXTRA = ["Exit Reason", "Bars Held", "Level"]


def _psy_prepare(data, sma_len, sw):
    df = data.reset_index(drop=True)
    o = df["Open"].to_numpy(float); h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float); c = df["Close"].to_numpy(float)
    utc = _as_utc(df["Time"])
    lon = utc.dt.tz_convert("Europe/London").dt.hour.to_numpy()
    nyh = utc.dt.tz_convert("America/New_York").dt.hour.to_numpy()
    ins = ((lon >= 8) & (lon < 17)) | ((nyh >= 8) & (nyh < 17))     # London / New York, 08:00-17:00 local, by bar open
    hs = pd.Series(h); ls = pd.Series(l)
    hl = hs.rolling(sw).max().shift(1).to_numpy(); hr = hs[::-1].rolling(sw).max().shift(1)[::-1].to_numpy()
    ll = ls.rolling(sw).min().shift(1).to_numpy(); lr = ls[::-1].rolling(sw).min().shift(1)[::-1].to_numpy()
    return dict(df=df, o=o, h=h, l=l, c=c, n=len(df), ins=ins, sma=pd.Series(c).rolling(sma_len).mean().to_numpy(),
                pH=(h > hl) & (h >= hr), pL=(l < ll) & (l <= lr), start=max(sma_len, sw * 2 + 2))


def _psy_signal(P, i, spacing, sw, lookback, buffer, use_sma, use_sessions):
    """(direction, level, stop) if a valid signal fires on the close of bar i, else None."""
    if i < P["start"]:
        return None
    c = P["c"]
    kp = np.floor(c[i - 1] / spacing); k = np.floor(c[i] / spacing)
    if k > kp:
        d = 1; L = k * spacing
    elif k < kp:
        d = -1; L = (k + 1) * spacing
    else:
        return None
    if use_sessions and not P["ins"][i]:
        return None
    if use_sma and not (c[i] > P["sma"][i] if d == 1 else c[i] < P["sma"][i]):
        return None
    sl = None
    for j in range(i - sw, max(i - lookback, sw) - 1, -1):
        if d == 1 and P["pL"][j] and P["l"][j] < L:
            sl = P["l"][j] - buffer; break
        if d == -1 and P["pH"][j] and P["h"][j] > L:
            sl = P["h"][j] + buffer; break
    if sl is None or (c[i] - sl) * d <= 0:
        return None
    return d, L, sl


def _psy_exit(P, i, d, sl, tp, timed_bars, be_offset):
    """Walk the bars after entry (close of bar i). Stop/target are checked first inside every bar (stop first if both).
    With timed_bars > 0: at the close of bar i+timed_bars a flat/losing trade exits; a winning trade gets stop = entry (+offset)."""
    o, h, l, c, n = P["o"], P["h"], P["l"], P["c"], P["n"]
    ent = c[i]; stop = sl; armed = False
    for j in range(i + 1, n):
        O, H, Lw = o[j], h[j], l[j]
        if d == 1:
            if O <= stop: return j, O, ("Break-even stop (gap)" if armed else "Stop (gap)")
            if O >= tp: return j, O, "Target (gap)"
            if Lw <= stop: return j, stop, ("Break-even stop" if armed else "Stop")
            if H >= tp: return j, tp, "Target"
        else:
            if O >= stop: return j, O, ("Break-even stop (gap)" if armed else "Stop (gap)")
            if O <= tp: return j, O, "Target (gap)"
            if H >= stop: return j, stop, ("Break-even stop" if armed else "Stop")
            if Lw <= tp: return j, tp, "Target"
        if timed_bars and not armed and j - i >= timed_bars:
            if (d == 1 and c[j] <= ent) or (d == -1 and c[j] >= ent):
                return j, c[j], "Time exit (loss)"
            armed = True
            stop = ent + be_offset if d == 1 else ent - be_offset
    return n - 1, c[n - 1], "Open at end of data"


def run_backtest_psych(data, spacing=100.0, sma_len=9, swing_bars=3, lookback=48, buffer=0.0, rr=2.0,
                       use_sma=True, use_sessions=True, timed_bars=0, be_offset=0.0):
    P = _psy_prepare(data, sma_len, swing_bars)
    n = P["n"]
    if n < P["start"] + 5:
        return _finish([], PSY_EXTRA)
    bar = _bar_delta(P["df"]["Time"]); times = pd.to_datetime(P["df"]["Time"]).to_numpy()
    rows = []; i = P["start"]
    while i < n:
        sig = _psy_signal(P, i, spacing, swing_bars, lookback, buffer, use_sma, use_sessions)
        if sig is None:
            i += 1; continue
        d, L, sl = sig; ent = P["c"][i]; risk = (ent - sl) * d; tp = ent + d * rr * risk
        j, xp, why = _psy_exit(P, i, d, sl, tp, int(timed_bars), be_offset)
        rows.append([pd.Timestamp(times[i]) + bar, pd.Timestamp(times[j]) + bar, "LONG" if d == 1 else "SHORT",
                     ent, sl, tp, xp, round(float((xp - ent) * d / risk), 3), why, j - i, L])
        i = j + 1
    return _finish(rows, PSY_EXTRA)


def compute_signal_psych(data, spacing=100.0, sma_len=9, swing_bars=3, lookback=48, buffer=0.0, rr=2.0,
                         use_sma=True, use_sessions=True, timed_bars=0, be_offset=0.0, **_ignored):
    P = _psy_prepare(data, sma_len, swing_bars)
    n = P["n"]
    if n < P["start"] + 5:
        return _empty_signal(None, "Not enough bars.")
    price = float(P["c"][-1])
    sig = _psy_signal(P, n - 1, spacing, swing_bars, lookback, buffer, use_sma, use_sessions)
    if sig is None:
        return _empty_signal(price, f"No level break on the latest bar (levels every {spacing:g}).")
    d, L, sl = sig; risk = (price - sl) * d
    return {"signal": "LONG" if d == 1 else "SHORT", "current_price": price, "entry": price, "stop": sl,
            "target": price + d * rr * risk,
            "note": f"Close broke the {L:g} level; stop at the swing behind the break. (A trade may already be open from an earlier signal.)"}


# ============================================================================
# 5. NY-OPEN 4th-CANDLE BREAKOUT (designed for 5-minute candles)
# ============================================================================
# Mark the high/low of the Nth candle counted from the New York open. From the next candle on, a candle CLOSING above the
# high is a long, below the low a short (entry at that close). An opposite signal offsets (closes) the open position and
# reverses. Positions are held to the end of the session unless stopped. Time zone: data is converted to New York time.
ORB_EXTRA = ["Exit Reason", "Session Date"]
ORB_SL_MODES = {"Far side of the marked candle": "range", "Beyond the breakout candle": "breakout", "No stop (offset / session end only)": "none"}


def _orb_prepare(data, open_h, open_m, end_h, end_m):
    df = data.reset_index(drop=True)
    utc = _as_utc(df["Time"])
    ny = utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    step = int(round(_bar_delta(df["Time"]).total_seconds() / 60.0))
    return dict(df=df, o=df["Open"].to_numpy(float), h=df["High"].to_numpy(float), l=df["Low"].to_numpy(float),
                c=df["Close"].to_numpy(float), tt=pd.to_datetime(df["Time"]).to_numpy(), n=len(df),
                hm=(ny.dt.hour * 60 + ny.dt.minute).to_numpy(), date=ny.dt.normalize().to_numpy(),
                dow=ny.dt.dayofweek.to_numpy(), step=step, open_hm=open_h * 60 + open_m, end_hm=end_h * 60 + end_m)


def _orb_sessions(P, nth):
    """Yield index arrays of each usable session (all first `nth` candles present)."""
    hm, date, dow, step = P["hm"], P["date"], P["dow"], P["step"]
    idx = np.flatnonzero((hm >= P["open_hm"]) & (hm < P["end_hm"]) & (dow < 5))
    if len(idx) == 0 or step <= 0:
        return
    brk = np.flatnonzero(np.r_[True, date[idx][1:] != date[idx][:-1]])
    ends = np.r_[brk[1:], len(idx)]
    for s0, e0 in zip(brk, ends):
        ii = idx[s0:e0]
        if len(ii) <= nth or hm[ii][:nth].tolist() != [P["open_hm"] + step * q for q in range(nth)]:
            continue
        yield ii


def run_backtest_orb(data, open_h=9, open_m=30, end_h=16, end_m=0, nth=4, sl_mode="range", max_entries=0):
    P = _orb_prepare(data, open_h, open_m, end_h, end_m)
    if P["n"] < 20 or P["step"] <= 0:
        return _finish([], ORB_EXTRA)
    o, h, l, c, tt, hm, date, step = P["o"], P["h"], P["l"], P["c"], P["tt"], P["hm"], P["date"], P["step"]
    delta = pd.Timedelta(minutes=step); rows = []
    for ii in _orb_sessions(P, nth):
        p4 = ii[nth - 1]; H4, L4 = h[p4], l[p4]
        pos = 0; ent = stop = risk = 0.0; etm = None; nent = 0
        post = ii[nth:]
        sday = str(pd.Timestamp(date[ii[0]]).date())

        def close_trade(p, px, why, at_close):
            rows.append([etm, pd.Timestamp(tt[p]) + (delta if at_close else pd.Timedelta(0)), "LONG" if pos == 1 else "SHORT",
                         ent, stop, NAN, px, round(float((px - ent) * pos / risk), 3), why, sday])

        for q, p in enumerate(post):
            if pos != 0 and stop == stop:
                if pos == 1 and o[p] <= stop: close_trade(p, o[p], "Stop (gap)", False); pos = 0
                elif pos == 1 and l[p] <= stop: close_trade(p, stop, "Stop", False); pos = 0
                elif pos == -1 and o[p] >= stop: close_trade(p, o[p], "Stop (gap)", False); pos = 0
                elif pos == -1 and h[p] >= stop: close_trade(p, stop, "Stop", False); pos = 0
            last = (q == len(post) - 1)
            want = 1 if c[p] > H4 else (-1 if c[p] < L4 else 0)
            if want != 0 and want != pos and not last:
                if pos != 0:
                    close_trade(p, c[p], "Opposite signal", True); pos = 0
                if max_entries <= 0 or nent < max_entries:
                    if sl_mode == "range":
                        stp = L4 if want == 1 else H4; rk = (c[p] - stp) * want
                    elif sl_mode == "breakout":
                        stp = l[p] if want == 1 else h[p]; rk = (c[p] - stp) * want
                    else:
                        stp = NAN; rk = (c[p] - L4) if want == 1 else (H4 - c[p])
                    if rk > 1e-9:
                        pos = want; ent = c[p]; stop = stp; risk = rk; etm = pd.Timestamp(tt[p]) + delta; nent += 1
        if pos != 0:
            close_trade(ii[-1], c[ii[-1]], "Session end", True)
    return _finish(rows, ORB_EXTRA)


def compute_signal_orb(data, open_h=9, open_m=30, end_h=16, end_m=0, nth=4, sl_mode="range", max_entries=0, **_ignored):
    P = _orb_prepare(data, open_h, open_m, end_h, end_m)
    n = P["n"]
    if n < 20 or P["step"] <= 0:
        return _empty_signal(None, "Not enough data.")
    c, h, l, hm, date, step = P["c"], P["h"], P["l"], P["hm"], P["date"], P["step"]
    last = n - 1; price = float(c[last])
    ii = np.flatnonzero((date == date[last]) & (hm >= P["open_hm"]) & (hm < P["end_hm"]))
    if len(ii) == 0 or hm[ii[0]] != P["open_hm"]:
        return _empty_signal(price, "The latest bar is outside the NY-open session (or its opening candle is missing).")
    if len(ii) <= nth or hm[ii][:nth].tolist() != [P["open_hm"] + step * q for q in range(nth)]:
        return _empty_signal(price, f"The {nth}th candle of the session has not closed yet.")
    p4 = ii[nth - 1]; H4, L4 = h[p4], l[p4]
    if hm[last] + step >= P["end_hm"]:
        return _empty_signal(price, "Last candle of the session - no new entries.")
    want = 1 if c[last] > H4 else (-1 if c[last] < L4 else 0)
    if want == 0:
        return _empty_signal(price, f"Inside the marked range: high {H4:g}, low {L4:g}.")
    stp = (L4 if want == 1 else H4) if sl_mode in ("range", "none") else (l[last] if want == 1 else h[last])
    return {"signal": "LONG" if want == 1 else "SHORT", "current_price": price, "entry": price, "stop": float(stp), "target": NAN,
            "note": f"Close beyond the marked candle (high {H4:g} / low {L4:g}). Hold to session end; opposite signal reverses. (A position may already be open from earlier in the session.)"}


# ===== CSV LOADER (for the "Upload CSV" data source) =====
def _load_csv(file_bytes):
    """Read an OHLC CSV ('Time (EET)' or 'Time' + Open/High/Low/Close[/Volume]) into the standard format.
    'Time (EET)' is read as UTC+2 and converted to UTC. Zero-volume filler bars are dropped."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    df.columns = [str(c).strip() for c in df.columns]
    if "Volume" in df.columns:
        vol = pd.to_numeric(df["Volume"], errors="coerce")
        if (vol > 0).any():
            df = df[vol > 0]
    time_col = "Time (EET)" if "Time (EET)" in df.columns else ("Time" if "Time" in df.columns else None)
    if time_col is None:
        raise ValueError("Column 'Time (EET)' or 'Time' not found in CSV.")
    for col in ["Open", "High", "Low", "Close"]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in CSV.")
    try:
        t = pd.to_datetime(df[time_col], format="%Y.%m.%d %H:%M:%S", errors="raise")
    except Exception:
        t = pd.to_datetime(df[time_col], errors="coerce")
    df = df.assign(Time=t).dropna(subset=["Time"])
    if df["Time"].dt.tz is None:
        df["Time"] = df["Time"].dt.tz_localize("Etc/GMT-2").dt.tz_convert("UTC")
    else:
        df["Time"] = df["Time"].dt.tz_convert("UTC")
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["Time", "Open", "High", "Low", "Close"]].dropna().sort_values("Time").reset_index(drop=True)


# ===== PRICE-SCALE & INSTRUMENT HELPERS =====
# The SMA-Slope and School Run defaults (SLOPE_THRESHOLD 0.00025, MIN_RISK_PRICE 0.0003, buffer 0.0002) are in raw
# price units tuned for FX around 1.10. On gold or an index (thousands / tens of thousands) they would be
# meaningless, so they are scaled by (median close / REF_PRICE).
REF_PRICE = 1.10


def price_scale(df):
    try:
        s = float(df["Close"].median()) / REF_PRICE
        return s if s > 0 else 1.0
    except Exception:
        return 1.0


CSV_NAME_HINTS = [
    (("USA30", "US30", "DJI", "DOW"), "US30"),
    (("USATECH", "NAS100", "NAS", "NDX", "NQ"), "NAS100"),
    (("USA500", "SP500", "SPX", "GSPC", "US500"), "SP500"),
    (("XAU", "GOLD"), "XAUUSD"),
    (("EURUSD",), "EURUSD"), (("GBPUSD",), "GBPUSD"), (("USDJPY",), "USDJPY"), (("AUDUSD",), "AUDUSD"),
]


def detect_instrument(filename):
    """Guess the instrument from an uploaded file name (e.g. USA30IDXUSD_..., USATECHIDXUSD_..., USA500IDXUSD_...)."""
    name = (filename or "").upper()
    for keys, label in CSV_NAME_HINTS:
        if any(k in name for k in keys):
            return label
    return None


# ===== CACHED FETCH =====
@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch(symbol, interval, source):
    if source == "Live (yfinance)":
        return fetch_ohlcv(symbol, interval=interval)
    else:
        freq = "h"; n_bars = 5000
        if interval == "5m": freq = "5min"; n_bars = 30000
        elif interval == "15m": freq = "15min"
        elif interval == "30m": freq = "30min"
        elif interval == "1d": freq = "D"
        syn = generate_synthetic_data(symbol, n=n_bars, freq=freq)
        # align synthetic bars to the clock (real exports start exactly on :00/:05/...), needed by session-based strategies
        syn["Time"] = pd.to_datetime(syn["Time"]).dt.floor("D" if freq == "D" else freq)
        return syn


RESAMPLE_RULES = {"As is": None, "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}


@st.cache_data(ttl=3600, show_spinner="Reading CSV...")
def cached_upload(file_bytes, resample_label):
    df = _load_csv(file_bytes)
    rule = RESAMPLE_RULES.get(resample_label)
    if rule:
        df = (df.set_index("Time")
                .resample(rule)
                .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
                .dropna()
                .reset_index())
    return df


# ===== UI =====
st.title("Multi-Strategy Trading Dashboard")
st.markdown("Choose a strategy, backtest against maximum yfinance history, and view today's live signal. Initial account **R100,000**.")

with st.sidebar:
    st.header("Settings")
    strategy = st.selectbox("Strategy", STRATEGIES)
    if strategy in STRATEGY_HELP:
        st.caption(STRATEGY_HELP[strategy])
    instrument = st.selectbox("Instrument", list(SUPPORTED_INSTRUMENTS.keys()))
    interval = st.selectbox("Interval", ["5m", "15m", "30m", "1h", "1d"], index=3)

    # defaults used by the original strategies
    scenario = None
    sma_period = 50
    rr_target = 2.0
    if strategy == "SMA-Slope Pullback":
        scenario = st.selectbox("Scenario", list(PARAMS.keys()))
        sma_period = st.number_input("SMA Period", min_value=10, max_value=200, value=50, step=1)
        rr_target = st.number_input("RR Target", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
    elif strategy == "School Run":
        rr_target = st.number_input("RR Target", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
    if strategy in ("SMA-Slope Pullback", "School Run"):
        scale_thr = st.checkbox("Scale price thresholds to the instrument's price level", value=True,
                                help="The default slope threshold / minimum risk / entry buffer are raw price values tuned for FX near 1.10. "
                                     "Scaling keeps them proportionate on gold, JPY pairs and indices (US30, NAS100, SP500).")
    else:
        scale_thr = False
    if strategy == "2-Candle Momentum":
        tc_body = st.slider("Min body / candle range", 0.30, 0.95, 0.60, 0.05)
        tc_rr = st.number_input("RR Target", min_value=0.5, max_value=10.0, value=1.5, step=0.5, key="tc_rr")
        tc_skip_asian = st.checkbox("Skip Asian session entries", value=True)
        tc_a_start = st.number_input("Asian session start (UTC hour)", min_value=0, max_value=23, value=0, step=1)
        tc_a_end = st.number_input("Asian session end (UTC hour)", min_value=0, max_value=23, value=9, step=1)
    elif strategy == "Turnaround Monday":
        mon_preset = st.selectbox("Variant", list(MONDAY_PRESETS.keys()))
        mon_ru = st.number_input("Stop distance / risk unit (% of price)", min_value=0.1, max_value=10.0, value=1.0, step=0.1,
                                 help="Used as the stop distance (1R) for 'Fixed %', and to express R when the stop is set to None.")
        mon_stop_label = st.selectbox("Stop loss", list(STOP_MODES.keys()), index=0,
                                      help="Fixed %: stop at the risk unit below entry. Monday low/high: stop beyond Monday's extreme "
                                           "(min 0.25 x risk unit). ATR: ATR x multiple. None = original rules with no stop.")
        mon_rr = st.number_input("RR Target (target = RR x stop distance, 0 = no target)", min_value=0.0, max_value=10.0, value=1.0, step=0.5)
        mon_close_exit = st.checkbox("Also exit on close beyond the prior day's high/low (original rule)", value=True)
        with st.expander("Advanced (override the variant)"):
            _pp = MONDAY_PRESETS[mon_preset]
            mon_ts = st.number_input("Time stop (days, 0 = off)", min_value=0, max_value=30, value=int(_pp["time_stop_days"]), step=1, key=f"mon_ts_{mon_preset}")
            mon_be = st.number_input("Break-even trigger (%, 0 = off)", min_value=0.0, max_value=10.0, value=float(_pp["be_pct"]), step=0.25, key=f"mon_be_{mon_preset}")
            mon_sma = st.checkbox("Weekly SMA trend filter", value=bool(_pp["use_sma"]), key=f"mon_sma_{mon_preset}")
            mon_short = st.checkbox("Allow shorts below the SMA", value=bool(_pp["allow_shorts"]), key=f"mon_short_{mon_preset}")
            mon_weeks = st.number_input("SMA length (weeks)", min_value=10, max_value=400, value=200, step=10)
            mon_roll = st.number_input("Day rollover (UTC hour, intraday data)", min_value=0, max_value=23, value=22, step=1)
            mon_atr_mult = st.number_input("ATR multiple (ATR stop)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
            mon_atr_len = st.number_input("ATR length (days)", min_value=2, max_value=100, value=14, step=1)
    elif strategy == "Little RZY":
        rzy_mode = st.radio("Exhaustion counter", ["Fixed (counts swings)", "As written in Pine (counts bars)"])
        rzy_pl = st.number_input("Pivot lookback left", min_value=1, max_value=30, value=5, step=1)
        rzy_pr = st.number_input("Pivot lookback right", min_value=1, max_value=30, value=5, step=1)
        rzy_age = st.number_input("Max patterns per trend", min_value=1, max_value=20, value=3, step=1)
        rzy_bb = st.checkbox("Bollinger stretch filter", value=True)
        rzy_stretch = st.slider("BB stretch (0-1)", 0.0, 1.0, 0.7, 0.05)
        rzy_buf = st.number_input("Stop buffer (x ATR)", min_value=0.0, max_value=3.0, value=0.25, step=0.05)
        rzy_cap = st.number_input("Target cap (R, 0 = measured move only)", min_value=0.0, max_value=10.0, value=3.0, step=0.5)
        rzy_long = st.checkbox("Enable longs", value=True)
        rzy_short = st.checkbox("Enable shorts", value=True)
    elif strategy == "Psychological Levels":
        psy_spacing = st.number_input("Level spacing (price units)", min_value=0.0001, value=float(PSY_SPACING.get(instrument, 100.0)),
                                      format="%.4f", key=f"psy_sp_{instrument}",
                                      help="Round-number grid. Gold: 100 (4000, 4100...). The defaults for other instruments are untested guesses.")
        psy_rr = st.number_input("RR Target", min_value=0.5, max_value=10.0, value=2.0, step=0.5, key="psy_rr")
        psy_sma = st.number_input("SMA length", min_value=2, max_value=200, value=9, step=1)
        psy_use_sma = st.checkbox("Require price on the right side of the SMA", value=True)
        psy_sess = st.checkbox("Only London / New York sessions", value=True)
        psy_sw = st.number_input("Swing pivot bars (each side)", min_value=1, max_value=10, value=3, step=1)
        psy_lb = st.number_input("Swing look-back (bars)", min_value=10, max_value=200, value=48, step=1)
        psy_buf = st.number_input("Stop buffer beyond swing (price units)", min_value=0.0, value=0.0, step=0.1)
        with st.expander("Timed exit / break-even (optional)"):
            psy_timed = st.checkbox("Enable timed exit", value=False,
                                    help="At the close of bar N after entry: flat/losing -> exit; winning -> stop moves to break-even and runs to target. In the gold backtest this made results slightly worse.")
            psy_tbars = st.number_input("Timed exit after N bars", min_value=5, max_value=500, value=100, step=5)
            psy_be_off = st.number_input("Break-even offset (price units)", min_value=0.0, value=0.0, step=0.1)
    elif strategy == "NY Open 4th-Candle Breakout":
        orb_nth = st.number_input("Marked candle number (counted from the open)", min_value=1, max_value=12, value=4, step=1)
        _c1, _c2 = st.columns(2)
        orb_oh = _c1.number_input("NY open hour (ET)", min_value=0, max_value=23, value=9, step=1)
        orb_om = _c2.number_input("NY open minute", min_value=0, max_value=59, value=30, step=5)
        _c3, _c4 = st.columns(2)
        orb_eh = _c3.number_input("Session end hour (ET)", min_value=0, max_value=23, value=16, step=1)
        orb_em = _c4.number_input("Session end minute", min_value=0, max_value=59, value=0, step=5)
        orb_sl = st.selectbox("Stop loss", list(ORB_SL_MODES.keys()), index=0,
                              help="Far side: long stop at the marked candle's low, short stop at its high. Beyond the breakout candle: tighter, more trades. None: only the opposite signal / session end close the trade.")
        orb_max = st.number_input("Max entries per session (0 = unlimited)", min_value=0, max_value=20, value=0, step=1,
                                  help="1 = take only the first breakout of the day (best variant in the gold/US30 tests).")
    initial_capital = st.number_input("Initial Capital (R)", min_value=1000, value=100000, step=1000)
    risk_pct = st.number_input("Risk per Trade (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    data_source = st.radio("Data Source", ["Live (yfinance)", "Synthetic", "Upload CSV"])
    uploaded = None
    resample_label = "As is"
    if data_source == "Upload CSV":
        uploaded = st.file_uploader("OHLC CSV (columns: Time (EET) or Time, Open, High, Low, Close)", type=["csv"])
        if uploaded is not None and detect_instrument(uploaded.name):
            st.caption(f"Detected instrument: **{detect_instrument(uploaded.name)}**")
        resample_label = st.selectbox("Resample to", list(RESAMPLE_RULES.keys()), index=0,
                                      help="Large 1-minute files: resample to 5m/15m/1h to keep the app fast. 'Time (EET)' is read as UTC+2.")
    run_btn = st.button("Run Backtest")

if run_btn:
    if data_source == "Upload CSV":
        if uploaded is None:
            st.error("Please upload a CSV file first.")
            st.stop()
        try:
            df = cached_upload(uploaded.getvalue(), resample_label)
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")
            st.stop()
        interval_label = f"uploaded CSV, {resample_label}"
        inst_label = detect_instrument(uploaded.name) or "CSV data"
    else:
        df = cached_fetch(instrument, interval, data_source)
        interval_label = interval
        inst_label = instrument
    if df is None or len(df) == 0:
        st.error("Failed to fetch data. Try another interval or use Synthetic data.")
    else:
        if strategy == "SMA-Slope Pullback":
            p = dict(PARAMS[scenario]); p["SMA_PERIOD"] = int(sma_period); p["RR_TARGET"] = float(rr_target)
            if scale_thr:
                _s = price_scale(df); p["SLOPE_THRESHOLD"] *= _s; p["MIN_RISK_PRICE"] *= _s
            trades = run_backtest_sma_slope(df, p); signal = compute_signal_sma_slope(df, p)
        elif strategy == "BOS/CHoCH Fibonacci":
            trades = run_backtest_fib(df, window=10); signal = compute_signal_fib(df, window=10)
        elif strategy == "School Run":
            _buf = 0.0002 * (price_scale(df) if scale_thr else 1.0)
            trades = run_backtest_school_run(df, rr_target=float(rr_target), buffer=_buf); signal = compute_signal_school_run(df, rr_target=float(rr_target), buffer=_buf)
        elif strategy == "2-Candle Momentum":
            kw = dict(body_ratio=float(tc_body), rr=float(tc_rr), skip_asian=bool(tc_skip_asian),
                      asian_start=int(tc_a_start), asian_end=int(tc_a_end))
            trades = run_backtest_two_candle(df, **kw); signal = compute_signal_two_candle(df, **kw)
        elif strategy == "Turnaround Monday":
            kw = dict(time_stop_days=int(mon_ts), be_pct=float(mon_be), use_sma=bool(mon_sma),
                      allow_shorts=bool(mon_short and mon_sma), sma_weeks=int(mon_weeks),
                      risk_unit_pct=float(mon_ru), rollover_utc_hour=int(mon_roll),
                      stop_mode=STOP_MODES[mon_stop_label], rr_target=float(mon_rr),
                      atr_mult=float(mon_atr_mult), atr_len=int(mon_atr_len), use_close_exit=bool(mon_close_exit))
            trades = run_backtest_monday(df, **kw); signal = compute_signal_monday(df, **kw)
        elif strategy == "Psychological Levels":
            kw = dict(spacing=float(psy_spacing), sma_len=int(psy_sma), swing_bars=int(psy_sw), lookback=int(psy_lb), buffer=float(psy_buf),
                      rr=float(psy_rr), use_sma=bool(psy_use_sma), use_sessions=bool(psy_sess),
                      timed_bars=int(psy_tbars) if psy_timed else 0, be_offset=float(psy_be_off))
            trades = run_backtest_psych(df, **kw); signal = compute_signal_psych(df, **kw)
        elif strategy == "NY Open 4th-Candle Breakout":
            kw = dict(open_h=int(orb_oh), open_m=int(orb_om), end_h=int(orb_eh), end_m=int(orb_em), nth=int(orb_nth),
                      sl_mode=ORB_SL_MODES[orb_sl], max_entries=int(orb_max))
            trades = run_backtest_orb(df, **kw); signal = compute_signal_orb(df, **kw)
        else:  # Little RZY
            kw = dict(pivot_left=int(rzy_pl), pivot_right=int(rzy_pr), max_age=int(rzy_age), use_bb=bool(rzy_bb),
                      stretch=float(rzy_stretch), stop_buf=float(rzy_buf), r_cap=float(rzy_cap),
                      longs=bool(rzy_long), shorts=bool(rzy_short),
                      exhaust_mode="bars" if rzy_mode.startswith("As written") else "swings")
            trades = run_backtest_rzy(df, **kw); signal = compute_signal_rzy(df, **kw)

        metrics = compute_metrics(trades)
        data_start = df["Time"].min(); data_end = df["Time"].max()
        st.caption(f"Backtest data: **{inst_label}**, **{data_start} → {data_end}** ({len(df)} bars, interval {interval_label}). Current signal from latest bar ({data_end}).")
        if scale_thr:
            st.caption(f"Price-based thresholds scaled x{price_scale(df):,.1f} for this instrument's price level (untick the sidebar option to use the raw defaults).")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current Signal", signal["signal"])
        col2.metric("Current Price", round(signal["current_price"], 4) if signal["current_price"] is not None else "N/A")
        col3.metric("Total Trades", str(metrics["Trades"]))
        col4.metric("Total R", str(round(metrics["Total R"], 2)))

        st.subheader("Current Setup (Today)")
        if signal["signal"] != "WAIT" and not np.isnan(signal["entry"]):
            s1, s2, s3 = st.columns(3)
            s1.metric("Entry", round(signal["entry"], 4)); s2.metric("Stop", round(signal["stop"], 4)); s3.metric("Target", round(signal["target"], 4))
        else:
            st.info("No active trade setup for today.")

        if signal.get("note"):
            st.caption(signal["note"])
        if strategy == "Turnaround Monday" and len(trades) == 0:
            st.warning("No trades. Daily-bar strategies need enough history (the weekly-SMA variants need 200+ weeks, i.e. use 1d / 'max' history or an uploaded CSV).")
        if strategy == "Psychological Levels" and len(trades) == 0:
            st.warning("No trades. This strategy needs many hourly bars (years) and a level spacing that fits the price - use an uploaded CSV, or adjust the spacing.")
        if strategy == "NY Open 4th-Candle Breakout":
            if len(trades) == 0:
                st.warning("No trades. This needs 5-minute (or finer) data covering the NY session: use 'Upload CSV' resampled to 5m, or interval 5m with Live data (about 60 days).")
            else:
                st.caption("Costs are not modelled. The test data showed ~2.5 trades per session, so realistic spread/slippage can remove the edge - check the Variants in the research workbook.")
        if strategy == "Little RZY" and rzy_mode.startswith("As written") and len(trades) < 10:
            st.info("The Pine script as written grows its exhaustion counter on every bar, so it only allows signals in the first few bars of a trend and trades very rarely. Switch to 'Fixed (counts swings)' to count swing structures instead.")

        st.subheader("Position Sizing (R100,000 account)")
        if signal["signal"] != "WAIT" and not np.isnan(signal["entry"]) and not np.isnan(signal["stop"]):
            sizing = position_sizing(initial_capital, risk_pct, signal["entry"], signal["stop"])
            p1, p2, p3 = st.columns(3)
            p1.metric("Risk Amount (R)", round(sizing["risk_amount"], 2)); p2.metric("Units", round(sizing["units"], 2)); p3.metric("Notional (R)", round(sizing["notional"], 2))
        else:
            st.info("Position sizing appears once a signal is active.")

        tab1, tab2, tab3 = st.tabs(["Performance Dashboard", "Trade Log", "Summary"])
        with tab1:
            st.subheader("Equity Curve")
            if len(trades) > 0:
                eq_df = trades[["Entry Time", "Equity"]].copy()
                initial_eq = pd.DataFrame({"Entry Time": [eq_df.iloc[0]["Entry Time"]], "Equity": [0]})
                eq_df = pd.concat([initial_eq, eq_df], ignore_index=True)
                fig = px.line(eq_df, x="Entry Time", y="Equity", markers=True, title="Equity Curve (R multiples)")
                st.plotly_chart(fig, width="stretch")
                fig2 = px.histogram(trades, x="R", nbins=40, title="Trade R-Distribution")
                st.plotly_chart(fig2, width="stretch")
            else:
                st.warning("No trades generated for the current parameters.")
        with tab2:
            st.subheader("Trade Log")
            if len(trades) > 0:
                st.dataframe(trades)
                csv = trades.to_csv(index=False)
                st.download_button("Download Trade Log CSV", data=csv, file_name="trade_log.csv", mime="text/csv")
            else:
                st.warning("No trades to display.")
        with tab3:
            st.subheader("Summary Metrics")
            display_df = format_metrics_for_display(metrics)
            st.dataframe(display_df)
            summary_csv = display_df.to_csv(index=False)
            st.download_button("Download Summary CSV", data=summary_csv, file_name="summary.csv", mime="text/csv")
else:
    st.info("Adjust settings in the sidebar and click **Run Backtest** to see results.")
