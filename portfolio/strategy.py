"""
Extra strategies for the Multi-Strategy Trading Dashboard.

Strategies in this module
-------------------------
1. 2-Candle Momentum      : two strong same-direction candles, entry at the 2nd close,
                            SL beyond the 1st candle, fixed RR target, Asian session skipped.
2. Turnaround Monday      : Mon close < Fri close < Thu close -> long at Monday close,
                            exit on the first close above the prior day's high.
                            Presets V1..V8 (time stop, break-even, weekly-SMA filter, shorts).
3. Little RZY             : pivot-based measured-move trend strategy (port of the Pine script),
                            variant "bars" = Pine exactly as written, "swings" = exhaustion
                            counter fixed to count swing structures.

Every run_backtest_* function returns a DataFrame with the dashboard's standard columns
[Entry Time, Exit Time, Direction, Entry, Stop, Target, Exit, R, Equity] plus a few extra
columns. Every compute_signal_* function returns
{signal, current_price, entry, stop, target, ...} like the built-in strategies.

R-multiple conventions
----------------------
* 2-Candle Momentum and Little RZY have a real stop, so R = result / initial stop distance.
* Turnaround Monday has NO stop in its rules. To keep the dashboard's R-based metrics
  meaningful, 1R is defined as `risk_unit_pct` % of the entry price (default 1%),
  i.e. R = return% / risk_unit_pct. Change the risk unit in the sidebar if you prefer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def run_backtest_monday(data, time_stop_days=0, be_pct=0.0, use_sma=False, allow_shorts=False,
                        sma_weeks=200, risk_unit_pct=1.0, rollover_utc_hour=22):
    """Turnaround Monday. Long: Mon<Fri<Thu closes -> buy Monday close. Exit at first close (Tue onward)
    above the prior day's high. Optional: time stop (exit at the close from day N if in loss),
    break-even stop (once +be_pct% in favour, stop = entry from the NEXT day), weekly-SMA filter
    (long above / short below, shorts mirror the logic: Mon>Fri>Thu, exit on close below prior low)."""
    v = to_daily(data, rollover_utc_hour)
    n = len(v)
    if n < 5:
        return _finish([], ["Return %", "Exit Reason", "Days Held"])
    wk, smamap = _weekly_sma_map(v, sma_weeks)
    O, H, L, C = (v[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ru = risk_unit_pct / 100.0
    rows = []; i = 2
    while i < n:
        d, sma = _monday_setup(v, i, use_sma, allow_shorts, wk, smamap)
        if d == 0:
            i += 1; continue
        ent = C[i]; armed = False; ex = None
        for j in range(i + 1, n):
            k = j - i
            if armed and ((d == 1 and L[j] <= ent) or (d == -1 and H[j] >= ent)):
                ex = (min(O[j], ent) if d == 1 else max(O[j], ent), "Break-even stop"); break
            if (d == 1 and C[j] > H[j - 1]) or (d == -1 and C[j] < L[j - 1]):
                ex = (C[j], "Close beyond prior-day extreme"); break
            if time_stop_days and k >= time_stop_days and ((d == 1 and C[j] < ent) or (d == -1 and C[j] > ent)):
                ex = (C[j], f"{time_stop_days}-day time stop (in loss)"); break
            if be_pct and ((d == 1 and H[j] >= ent * (1 + be_pct / 100)) or (d == -1 and L[j] <= ent * (1 - be_pct / 100))):
                armed = True
        if ex is None:
            j = n - 1; ex = (C[j], "Open at end of data")
        px, why = ex
        ret = (px - ent) / ent * d
        rows.append([v["Time"][i], v["Time"][j], "LONG" if d == 1 else "SHORT", ent, NAN, NAN, px,
                     round(ret / ru, 3), round(ret * 100, 3), why, j - i])
        i = j + 1
    return _finish(rows, ["Return %", "Exit Reason", "Days Held"])


def compute_signal_monday(data, use_sma=False, allow_shorts=False, sma_weeks=200, risk_unit_pct=1.0,
                          rollover_utc_hour=22, **_ignored):
    """Signal on the latest daily bar. Only Mondays can fire. Entry = Monday close; 'target' shows the
    exit trigger level (close above Monday's high for longs / below Monday's low for shorts);
    'stop' is a REFERENCE level at the risk unit - the strategy has no stop - used only for sizing."""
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
    stop = price * (1 - ru) if d == 1 else price * (1 + ru)
    target = float(v["High"][i]) if d == 1 else float(v["Low"][i])
    return {"signal": "LONG" if d == 1 else "SHORT", "current_price": price, "entry": price, "stop": stop,
            "target": target, "note": "Entry at Monday close. Target = exit trigger level (close beyond it). Stop is a reference for sizing only."}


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
