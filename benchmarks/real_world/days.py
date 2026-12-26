"""A "random trading day after the cutoff" world: one row per US trading day, 2 Nov - 22 Dec 2026.

All series close at 4 pm New York time, so a row is one moment.  Too few rows for
exact pair truths, but every row is a fresh draw no forecasting model has seen.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .people import CACHE, People

TICKERS = {"SPY": "the S&P 500 (SPY)", "QQQ": "the Nasdaq 100 (QQQ)", "IWM": "US small caps (IWM)", "EEM": "emerging-market stocks (EEM)", "VGK": "European stocks (VGK)", "EWJ": "Japanese stocks (EWJ)", "FXI": "large Chinese stocks (FXI)",
           "TLT": "long US Treasury bonds (TLT)", "HYG": "US high-yield bonds (HYG)", "GLD": "gold (GLD)", "SLV": "silver (SLV)", "USO": "crude oil (USO)", "UNG": "natural gas (UNG)", "UUP": "the US dollar index (UUP)", "IBIT": "Bitcoin (IBIT)",
           "XLE": "US energy stocks (XLE)", "XLF": "US financials (XLF)", "XLU": "US utilities (XLU)", "XLV": "US health care (XLV)", "XLP": "US consumer staples (XLP)", "SMH": "semiconductors (SMH)", "KRE": "US regional banks (KRE)", "ITB": "US homebuilders (ITB)", "GDX": "gold miners (GDX)",
           "NVDA": "Nvidia", "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet", "AMZN": "Amazon", "META": "Meta", "TSLA": "Tesla", "AMD": "AMD", "INTC": "Intel", "NFLX": "Netflix", "JPM": "JPMorgan", "XOM": "ExxonMobil", "LLY": "Eli Lilly", "UNH": "UnitedHealth", "BA": "Boeing",
           "WMT": "Walmart", "COST": "Costco", "KO": "Coca-Cola", "DAL": "Delta Air Lines", "COIN": "Coinbase", "PLTR": "Palantir", "^VIX": "the VIX volatility index"}
BIG = [("SPY", 1.), ("SPY", -1.), ("QQQ", 1.5), ("NVDA", 2.), ("NVDA", -2.), ("TSLA", 3.), ("IBIT", 3.), ("USO", 2.), ("USO", -2.), ("GLD", 1.), ("TLT", .7), ("SMH", -2.), ("^VIX", 7.)]


def daily(ticker, start, end):
    """[(date in exchange time, close)] from Yahoo, cached."""
    path = os.path.join(CACHE, "px", f"{ticker.replace('^', '_').replace('=', '-')}_{start}_{end}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        a, b = (int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp()) for d in (start, end))
        r = subprocess.run(["curl", "-sf", "-m", "30", "-A", "Mozilla/5.0", f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?period1={a}&period2={b + 86400}&interval=1d"], capture_output=True, text=True, check=True).stdout
        j = json.loads(r)["chart"]["result"][0]; off = j["meta"]["gmtoffset"]
        json.dump([[dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date().isoformat(), c] for t, c in zip(j["timestamp"], j["indicators"]["quote"][0]["close"]) if c], open(path, "w"))
    return [tuple(x) for x in json.load(open(path))]


def facts():
    n = lambda t: t.replace("^", ""); out = {f"{n(t)}_up": (t, 0., f"{d} closes higher than the day before") for t, d in TICKERS.items()}
    for t, k in BIG:
        out[f"{n(t)}_{'rise' if k > 0 else 'fall'}{abs(k):g}".replace(".", "p")] = (t, k, f"{TICKERS[t]} {'rises' if k > 0 else 'falls'} by more than {abs(k):g}% on the day")
    return out


POPULATION = "a randomly chosen US trading day from 2 November to 22 December 2026 (closing prices against the previous close)"


def load() -> People:
    F = facts()
    with ThreadPoolExecutor(6) as ex:
        px = dict(zip(TICKERS, ex.map(lambda t: dict(daily(t, "2026-10-26", "2026-12-22")), TICKERS)))
    days = sorted(set.intersection(*[set(p) for p in px.values()])); B = []
    for a, b in zip(days, days[1:]):
        if b >= "2026-11-02":
            r = {t: 100 * (p[b] / p[a] - 1) for t, p in px.items()}
            B.append([float(r[t] > k if k >= 0 else r[t] < k) for t, k, _ in F.values()])
    return People("days", POPULATION, list(F), [f[2] for f in F.values()], np.array(B), np.ones(len(B)))
