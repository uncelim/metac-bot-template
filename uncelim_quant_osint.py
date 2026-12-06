"""
UncelimAll Institutional Quantitative Monte Carlo + Live Market + Polymarket + News OSINT Engine (v3.0)
100% Python stdlib — zero extra package dependencies, zero extra paid API keys required.
Includes Institutional Quant Stack:
- Wilder RSI(14) Exhaustion & Mean-Reversion Guard (RSI < 33 oversold / RSI > 74 overbought protection)
- Hurst Exponent (H) via Multi-Scale Rescaled Range (R/S) analysis
- Ornstein-Uhlenbeck (O-U) Mean-Reversion Speed (theta), Half-Life (t_1/2), and Equilibrium Z-Score
- RiskMetrics EWMA Volatility (lambda = 0.94) & Volatility Clustering Shock Scaling
- 95% / 99% Empirical CVaR (Expected Shortfall) & Cornish-Fisher Skewness / Excess Kurtosis
- Institutional Quarter-Kelly Criterion (0.25 * f*)
Designed for Metaculus FutureEval, MiniBench & Market Pulse AI Forecasting Tournaments.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; UncelimAll-Forecaster/3.0)",
    "Accept": "application/json, application/xml, text/csv, */*",
}

ASSET_PATTERNS: list[tuple[str, str, str, bool]] = [
    (r"\bvix\b", "^VIX", "CBOE VIX", False),
    (r"\bnvidia\b|\bnvda\b", "NVDA", "Nvidia (NVDA)", False),
    (r"\bmicrosoft\b|\bmsft\b", "MSFT", "Microsoft (MSFT)", False),
    (r"\bapple\b|\baapl\b", "AAPL", "Apple (AAPL)", False),
    (r"\bmoderna\b|\bmrna\b", "MRNA", "Moderna (MRNA)", False),
    (r"\bs&p\s*500\b|\bsp500\b|\bs&p\s*futures\b", "^GSPC", "S&P 500", False),
    (r"\bnasdaq[\s-]*100\b|\bnasdaq\b", "^NDX", "Nasdaq-100", False),
    (r"\bcrude\s+oil\b|\bwti\b|\boil\s+futures\b", "CL=F", "WTI Crude Oil Futures", False),
    (r"\bgold\s+futures\b|\bgold\s+price\b|\bgold\b", "GC=F", "Gold Futures", False),
    (r"\bsilver\s+futures\b|\bsilver\s+price\b|\bsilver\b", "SI=F", "Silver Futures", False),
    (r"\bust\s*10y\b|\b10[\s-]*year\s+treasury\b|\b10y\s+yield\b", "^TNX", "US 10Y Treasury Yield (%)", False),
    (r"\bbitcoin\b|\bbtc\b", "BTC-USD", "Bitcoin (BTC-USD)", True),
    (r"\bethereum\b|\beth\b", "ETH-USD", "Ethereum (ETH-USD)", True),
    (r"\bsolana\b|\bsol\b", "SOL-USD", "Solana (SOL-USD)", True),
    (r"\bsui\b", "SUI20947-USD", "Sui Network (SUI-USD)", True),
    (r"\bxrp\b|\bripple\b", "XRP-USD", "XRP (XRP-USD)", True),
    (r"\boracle\b|\borcl\b", "ORCL", "Oracle (ORCL)", False),
    (r"\bmicron\b", "MU", "Micron (MU)", False),
    (r"\btesla\b|\btsla\b", "TSLA", "Tesla (TSLA)", False),
    (r"\bamazon\b|\bamzn\b", "AMZN", "Amazon (AMZN)", False),
    (r"\balphabet\b|\bgoogl\b", "GOOGL", "Alphabet (GOOGL)", False),
    (r"\bmeta\s+platforms\b", "META", "Meta Platforms (META)", False),
    (r"\bamd\b", "AMD", "AMD", False),
    (r"\bbroadcom\b|\bavgo\b", "AVGO", "Broadcom (AVGO)", False),
    (r"\bnatural\s+gas\b", "NG=F", "Natural Gas Futures", False),
    (r"\beur/usd\b|\beurusd\b", "EURUSD=X", "EUR/USD", False),
    (r"\busd/jpy\b|\busdjpy\b", "JPY=X", "USD/JPY", False),
    (r"\busd/try\b|\busdtry\b", "TRY=X", "USD/TRY", False),
]

FRED_PATTERNS: list[tuple[str, str, str, bool]] = [
    (r"\bhigh\s+yield\b|\boption[\s-]*adjusted\s+spread\b|\bbofa\b|\bhy\s+oas\b", "BAMLH0A0HYM2", "ICE BofA US High Yield OAS (%)", True),
    (r"\bust\s*10y\b|\b10[\s-]*year\s+treasury\b|\b10y\s+yield\b", "DGS10", "US 10Y Treasury Constant Maturity Yield (%)", True),
    (r"\bunleaded\s+gas\b|\bgas\s+in\s+the\s+u\.?s\.?\b|\bgallon\b", "GASREGW", "US Regular All Formulations Gas Price ($/gal)", True),
    (r"\bfomc\b|\bfed\s+funds\b|\bfederal\s+reserve\b", "DFF", "Effective Federal Funds Rate (%)", True),
    (r"\bunemployment\s+rate\b", "UNRATE", "US Unemployment Rate (%)", True),
    (r"\bcpi\b|\binflation\b", "CPIAUCSL", "US CPI All Urban Consumers", False),
]

STOPWORDS = {
    "what", "will", "the", "be", "of", "in", "on", "to", "for", "a", "an", "and",
    "or", "by", "at", "from", "these", "this", "that", "over", "how", "much",
    "many", "which", "who", "when", "where", "is", "are", "was", "were", "before",
    "after", "during", "between", "according", "periods", "period", "biweekly",
    "value", "ending", "total", "price", "returns", "exceed", "first", "reported",
    "quarter", "fiscal", "distinct", "average", "regular", "fall", "below", "above",
    "win", "vote", "against", "announced", "2026", "2027", "q4", "q1", "q2", "q3",
}


def _http_get_text(url: str, timeout: int = 10) -> str | None:
    try:
        req = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status < 200 or resp.status >= 300:
                return None
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.debug("HTTP GET failed for %s: %s", url, exc)
        return None


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 10) -> Any | None:
    try:
        body = json.dumps(payload).encode("utf-8")
        headers = {**HTTP_HEADERS, "Content-Type": "application/json"}
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status < 200 or resp.status >= 300:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        logger.debug("HTTP POST failed for %s: %s", url, exc)
        return None


def _percentiles(values: list[float], pcts: tuple[int, ...] = (10, 20, 40, 50, 60, 80, 90)) -> dict[int, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    out: dict[int, float] = {}
    for p in pcts:
        idx = (p / 100.0) * (n - 1)
        lo = int(math.floor(idx))
        hi = min(n - 1, int(math.ceil(idx)))
        frac = idx - lo
        out[p] = s[lo] + frac * (s[hi] - s[lo])
    return out


def compute_institutional_quant_metrics(closes: list[float], is_crypto: bool = False) -> dict[str, Any]:
    """
    Computes institutional quant metrics used by systematic desks (Two Sigma / Citadel / AQR / RiskMetrics):
    - Wilder RSI(14), EMA20, EMA50 & Exhaustion Guard (RSI < 33 oversold / RSI > 74 overbought)
    - Hurst Exponent (H) via Multi-Scale Rescaled Range (R/S)
    - Ornstein-Uhlenbeck (O-U) Mean-Reversion Speed (theta), Half-Life (days), Equilibrium Z-Score
    - RiskMetrics EWMA Volatility (lambda = 0.94) & Volatility Clustering Multiplier
    - 95% Empirical VaR & CVaR (Expected Shortfall), Skewness & Excess Kurtosis
    - Quarter-Kelly Optimal Allocation Fraction (0.25 * f*)
    """
    n = len(closes)
    if n < 20:
        return {}

    ann_days = 365.0 if is_crypto else 252.0
    last_close = closes[-1]

    # 1. EMA20 & EMA50
    def _ema(arr: list[float], period: int) -> float:
        k = 2.0 / (period + 1.0)
        val = arr[0]
        for x in arr[1:]:
            val = x * k + val * (1.0 - k)
        return val

    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, min(50, n))

    # 2. Wilder RSI(14)
    period = 14
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    if len(gains) >= period:
        avg_g = sum(gains[:period]) / period
        avg_l = sum(losses[:period]) / period
        for i in range(period, len(gains)):
            avg_g = (avg_g * (period - 1) + gains[i]) / period
            avg_l = (avg_l * (period - 1) + losses[i]) / period
        rsi14 = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    else:
        rsi14 = 50.0

    # 3. Log returns, EWMA Volatility (RiskMetrics lambda = 0.94), Skewness, Excess Kurtosis, CVaR 95%
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, n) if closes[i - 1] > 0]
    k_rets = len(rets)
    mean_ret = sum(rets) / max(1, k_rets)
    var_hist = sum((r - mean_ret) ** 2 for r in rets[-60:]) / max(1, len(rets[-60:]))
    sigma_hist = math.sqrt(max(1e-10, var_hist))

    lam = 0.94
    ewma_var = var_hist
    for r in rets[-60:]:
        ewma_var = lam * ewma_var + (1.0 - lam) * (r * r)
    sigma_ewma = math.sqrt(max(1e-10, ewma_var))
    vol_cluster_ratio = max(0.65, min(1.65, sigma_ewma / max(1e-8, sigma_hist)))

    # Skewness & Excess Kurtosis
    if k_rets >= 20 and sigma_hist > 1e-8:
        recent_r = rets[-60:]
        mr = sum(recent_r) / len(recent_r)
        sd = math.sqrt(max(1e-10, sum((x - mr) ** 2 for x in recent_r) / len(recent_r)))
        skew = sum(((x - mr) / sd) ** 3 for x in recent_r) / len(recent_r)
        kurt_excess = (sum(((x - mr) / sd) ** 4 for x in recent_r) / len(recent_r)) - 3.0
    else:
        skew = 0.0
        kurt_excess = 0.0

    # Empirical 95% VaR & CVaR (Expected Shortfall)
    sorted_r = sorted(rets[-120:])
    tail_idx = max(1, int(math.floor(0.05 * len(sorted_r))))
    var_95_pct = -sorted_r[tail_idx - 1] * 100.0
    cvar_95_pct = -(sum(sorted_r[:tail_idx]) / tail_idx) * 100.0

    # 4. Hurst Exponent (H) via Multi-Scale Rescaled Range (R/S)
    log_lags: list[float] = []
    log_rs: list[float] = []
    for lag in (8, 12, 16, 24, 32, 48):
        if k_rets < lag * 2:
            continue
        n_chunks = k_rets // lag
        rs_vals: list[float] = []
        for c_idx in range(n_chunks):
            sub = rets[c_idx * lag : (c_idx + 1) * lag]
            m_sub = sum(sub) / lag
            dev = [x - m_sub for x in sub]
            cum: list[float] = []
            acc = 0.0
            for d in dev:
                acc += d
                cum.append(acc)
            r_val = max(cum) - min(cum)
            s_val = math.sqrt(sum(d * d for d in dev) / lag)
            if s_val > 1e-10 and r_val > 0:
                rs_vals.append(r_val / s_val)
        if rs_vals:
            log_lags.append(math.log(lag))
            log_rs.append(math.log(sum(rs_vals) / len(rs_vals)))

    if len(log_lags) >= 2:
        mx = sum(log_lags) / len(log_lags)
        my = sum(log_rs) / len(log_rs)
        num = sum((x - mx) * (y - my) for x, y in zip(log_lags, log_rs))
        den = sum((x - mx) ** 2 for x in log_lags)
        hurst = max(0.15, min(0.85, num / den if den > 1e-10 else 0.50))
    else:
        hurst = 0.50

    # 5. Ornstein-Uhlenbeck (O-U) Mean-Reversion Speed (theta), Half-Life & Z-Score vs 20-bar equilibrium
    recent_p = closes[-40:] if n >= 40 else closes
    log_p = [math.log(max(1e-8, p)) for p in recent_p]
    if len(log_p) >= 15:
        x_prev = log_p[:-1]
        y_curr = log_p[1:]
        mx = sum(x_prev) / len(x_prev)
        my = sum(y_curr) / len(y_curr)
        num = sum((x - mx) * (y - my) for x, y in zip(x_prev, y_curr))
        den = sum((x - mx) ** 2 for x in x_prev)
        b_ar1 = num / den if den > 1e-10 else 0.95
        b_clamped = max(0.50, min(0.992, b_ar1))
        theta_ou = -math.log(b_clamped)
        half_life_days = math.log(2.0) / max(1e-4, theta_ou)
    else:
        theta_ou = 0.05
        half_life_days = 13.86

    p_slice20 = closes[-20:]
    m20 = sum(p_slice20) / len(p_slice20)
    sd20 = math.sqrt(max(1e-10, sum((p - m20) ** 2 for p in p_slice20) / len(p_slice20)))
    ou_zscore = (last_close - m20) / sd20 if sd20 > 1e-8 else 0.0

    # 6. Exhaustion & Regime Classification (The SUI / BTC Guard)
    is_oversold = rsi14 < 33.0 or ou_zscore < -1.85
    is_overbought = rsi14 > 74.0 or ou_zscore > 1.85
    if is_oversold:
        regime = "OVERSOLD_EXHAUSTION (SHORT BLOCKED / O-U MEAN-REVERSION BOUNCE BIAS)"
    elif is_overbought:
        regime = "OVERBOUGHT_EXHAUSTION (LONG BLOCKED / O-U MEAN-REVERSION PULLBACK BIAS)"
    elif hurst < 0.45:
        regime = "MEAN_REVERTING_REGIME (H < 0.45)"
    elif hurst > 0.55:
        regime = "TREND_PERSISTENT_REGIME (H > 0.55)"
    else:
        regime = "NEUTRAL_RANDOM_WALK_EQUILIBRIUM"

    # 7. Quarter-Kelly Optimal Fraction (0.25 * f*)
    shrunk_daily_drift = mean_ret * 0.25
    raw_kelly = shrunk_daily_drift / max(1e-6, sigma_ewma ** 2)
    quarter_kelly = max(-0.25, min(0.25, 0.25 * raw_kelly))

    return {
        "rsi14": round(rsi14, 1),
        "ema20": ema20,
        "ema50": ema50,
        "hurst": round(hurst, 3),
        "theta_ou": round(theta_ou, 4),
        "half_life_days": round(half_life_days, 1),
        "ou_zscore": round(ou_zscore, 2),
        "sigma_hist_ann_pct": round(sigma_hist * math.sqrt(ann_days) * 100.0, 1),
        "sigma_ewma_ann_pct": round(sigma_ewma * math.sqrt(ann_days) * 100.0, 1),
        "vol_cluster_ratio": round(vol_cluster_ratio, 2),
        "var_95_daily_pct": round(var_95_pct, 2),
        "cvar_95_daily_pct": round(cvar_95_pct, 2),
        "skew": round(skew, 2),
        "kurt_excess": round(kurt_excess, 2),
        "quarter_kelly_pct": round(quarter_kelly * 100.0, 1),
        "is_oversold": is_oversold,
        "is_overbought": is_overbought,
        "regime": regime,
    }


def _estimate_horizon_trading_days(question_text: str, is_crypto: bool = False) -> int:
    low = question_text.lower()
    if "biweekly" in low:
        return 14 if is_crypto else 10
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    m = re.search(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})\s*(?:to|[-–—])\s*(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+)?(\d{1,2})\b",
        low,
    )
    if m:
        m1 = months[m.group(1)]
        d1 = int(m.group(2))
        m2 = months.get(m.group(3), m1) if m.group(3) else m1
        d2 = int(m.group(4))
        yr = datetime.now(timezone.utc).year
        try:
            dt1 = datetime(yr, m1, d1)
            dt2 = datetime(yr if m2 >= m1 else yr + 1, m2, d2)
            cal_days = max(1, (dt2 - dt1).days + 1)
            return cal_days if is_crypto else max(1, round(cal_days * 5 / 7))
        except ValueError:
            pass
    return 14 if is_crypto else 10


def fetch_yahoo_ohlcv(symbol: str, range_str: str = "6mo") -> list[dict[str, Any]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range={range_str}&interval=1d"
    txt = _http_get_text(url, timeout=10)
    if not txt:
        return []
    try:
        data = json.loads(txt)
        res = (data.get("chart", {}).get("result") or [None])[0]
        if not res:
            return []
        timestamps = res.get("timestamp") or []
        quote = (res.get("indicators", {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        bars: list[dict[str, Any]] = []
        for i, ts in enumerate(timestamps):
            c = closes[i] if i < len(closes) else None
            if c is None or not math.isfinite(float(c)) or float(c) <= 0:
                continue
            h = highs[i] if i < len(highs) and highs[i] is not None else c
            l = lows[i] if i < len(lows) and lows[i] is not None else c
            o = opens[i] if i < len(opens) and opens[i] is not None else c
            day = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            bars.append({"date": day, "open": float(o), "high": float(h), "low": float(l), "close": float(c)})
        return bars
    except Exception:
        return []


def fetch_fred_series(series_id: str, limit: int = 120) -> list[tuple[str, float]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(series_id)}"
    txt = _http_get_text(url, timeout=10)
    if not txt:
        return []
    rows: list[tuple[str, float]] = []
    for line in txt.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        val_str = parts[1].strip()
        if not val_str or val_str == ".":
            continue
        try:
            val = float(val_str)
            if math.isfinite(val):
                rows.append((parts[0].strip(), val))
        except ValueError:
            continue
    return rows[-limit:]


def run_uncelim_quant_block(question_text: str) -> str:
    low = question_text.lower()
    matched_assets: list[tuple[int, str, str, bool]] = []
    seen_syms: set[str] = set()
    for pat, sym, label, is_crypto in ASSET_PATTERNS:
        m = re.search(pat, low)
        if m and sym not in seen_syms:
            seen_syms.add(sym)
            matched_assets.append((m.start(), sym, label, is_crypto))
    matched_assets.sort(key=lambda x: x[0])

    matched_fred: list[tuple[str, str, bool]] = []
    seen_fred: set[str] = set()
    for pat, sid, label, is_add in FRED_PATTERNS:
        if re.search(pat, low) and sid not in seen_fred:
            seen_fred.add(sid)
            matched_fred.append((sid, label, is_add))

    if not matched_assets and not matched_fred:
        return ""

    rng = random.Random(42)
    n_sims = 10000
    lines: list[str] = ["=== UNCELIMALL INSTITUTIONAL QUANT & MONTE CARLO ENGINE v3.0 (10,000 PATHS) ==="]
    is_spread_q = bool(re.search(r"\bexceed\b|\boutperform\b|\bspread\s+between\b|\bminus\b", low))
    is_intraday_max_q = bool(re.search(r"\bmaximum\s+intraday\b|\bintraday\s+(?:high|max|peak)\b|\bhighest\s+intraday\b", low))

    asset_bars: dict[str, list[dict[str, Any]]] = {}
    asset_quant: dict[str, dict[str, Any]] = {}
    for _, sym, label, is_crypto in matched_assets[:3]:
        bars = fetch_yahoo_ohlcv(sym, "6mo")
        if len(bars) >= 20:
            asset_bars[sym] = bars
            last = bars[-1]
            c5 = bars[-6]["close"] if len(bars) >= 6 else bars[0]["close"]
            c20 = bars[-21]["close"] if len(bars) >= 21 else bars[0]["close"]
            closes = [b["close"] for b in bars]
            qm = compute_institutional_quant_metrics(closes, is_crypto=is_crypto)
            asset_quant[sym] = qm
            lines.append(
                f"- [Yahoo Live] {label} ({sym}) as of {last['date']}: Close={last['close']:.4f} "
                f"(High={last['high']:.4f}, Low={last['low']:.4f}) | 5d={((last['close']/c5)-1)*100:+.2f}%, "
                f"20d={((last['close']/c20)-1)*100:+.2f}% | EMA20={qm.get('ema20', last['close']):.4f}, EMA50={qm.get('ema50', last['close']):.4f}"
            )
            lines.append(
                f"  [Institutional Quant Telemetry]: RSI(14)={qm.get('rsi14')} | Hurst(R/S)={qm.get('hurst')} | "
                f"O-U Z-Score={qm.get('ou_zscore'):+.2f} (Half-Life={qm.get('half_life_days')}d, theta={qm.get('theta_ou')}) | "
                f"EWMA Vol(λ=0.94)={qm.get('sigma_ewma_ann_pct')}% vs 60d Hist.Vol={qm.get('sigma_hist_ann_pct')}% (Cluster={qm.get('vol_cluster_ratio')}x)"
            )
            lines.append(
                f"  [Tail Risk & Regime Guard]: 1d VaR95={qm.get('var_95_daily_pct')}% | 1d CVaR95(Expected Shortfall)={qm.get('cvar_95_daily_pct')}% | "
                f"Skew={qm.get('skew'):+.2f}, Ex.Kurt={qm.get('kurt_excess'):+.2f} | Quarter-Kelly={qm.get('quarter_kelly_pct'):+.1f}% | "
                f"Regime={qm.get('regime')}"
            )

    # 1. Correlated Pairwise Return Spread Monte Carlo (EWMA-scaled + drift-shrunk 85% toward 0)
    if is_spread_q and len(matched_assets) >= 2:
        _, sym_a, label_a, crypto_a = matched_assets[0]
        _, sym_b, label_b, crypto_b = matched_assets[1]
        bars_a = asset_bars.get(sym_a, [])
        bars_b = asset_bars.get(sym_b, [])
        if len(bars_a) >= 25 and len(bars_b) >= 25:
            map_a = {b["date"]: b["close"] for b in bars_a}
            map_b = {b["date"]: b["close"] for b in bars_b}
            common_dates = sorted(set(map_a.keys()) & set(map_b.keys()))
            raw_pairs: list[tuple[float, float]] = []
            for i in range(1, len(common_dates)):
                d0, d1 = common_dates[i - 1], common_dates[i]
                ra = map_a[d1] / map_a[d0] - 1.0
                rb = map_b[d1] / map_b[d0] - 1.0
                raw_pairs.append((ra, rb))
            if len(raw_pairs) >= 20:
                k = len(raw_pairs)
                ma = sum(x for x, _ in raw_pairs) / k
                mb = sum(y for _, y in raw_pairs) / k
                cov = sum((x - ma) * (y - mb) for x, y in raw_pairs)
                va = math.sqrt(sum((x - ma) ** 2 for x, _ in raw_pairs))
                vb = math.sqrt(sum((y - mb) ** 2 for _, y in raw_pairs))
                corr = cov / (va * vb) if va > 0 and vb > 0 else 0.0
                scale_a = float(asset_quant.get(sym_a, {}).get("vol_cluster_ratio", 1.0))
                scale_b = float(asset_quant.get(sym_b, {}).get("vol_cluster_ratio", 1.0))
                adj_pairs = [
                    ((ra - ma) * scale_a + 0.15 * ma, (rb - mb) * scale_b + 0.15 * mb)
                    for ra, rb in raw_pairs
                ]
                horizon = _estimate_horizon_trading_days(question_text, is_crypto=(crypto_a or crypto_b))
                spreads_pct: list[float] = []
                for _ in range(n_sims):
                    cum_a = 1.0
                    cum_b = 1.0
                    for _ in range(horizon):
                        ra, rb = adj_pairs[rng.randrange(k)]
                        cum_a *= (1.0 + ra)
                        cum_b *= (1.0 + rb)
                    spreads_pct.append(((cum_a - 1.0) - (cum_b - 1.0)) * 100.0)
                pcts = _percentiles(spreads_pct)
                lines.append(
                    f"- [Correlated Spread Monte Carlo (EWMA-Scaled & Drift-Shrunk) | {label_a} minus {label_b} | "
                    f"Horizon={horizon} trading days | Hist.Pairs={k} | Corr={corr:+.2f}]:"
                )
                lines.append(
                    "  Empirical Return Spread (percentage points): "
                    + ", ".join(f"P{p}={pcts[p]:+.2f}%" for p in (10, 20, 40, 50, 60, 80, 90))
                )

    # 2. Intraday Maximum Peak Monte Carlo (e.g., VIX intraday max)
    elif is_intraday_max_q and matched_assets:
        _, sym, label, is_crypto = matched_assets[0]
        bars = asset_bars.get(sym, [])
        if len(bars) >= 25:
            horizon = _estimate_horizon_trading_days(question_text, is_crypto=is_crypto)
            daily_moves = [
                (bars[i]["close"] / bars[i - 1]["close"], max(1.0, bars[i]["high"] / bars[i]["close"]))
                for i in range(1, len(bars))
            ]
            k = len(daily_moves)
            cur = bars[-1]["close"]
            peaks: list[float] = []
            for _ in range(n_sims):
                lvl = cur
                peak = cur
                for _ in range(horizon):
                    mult, hi_ratio = daily_moves[rng.randrange(k)]
                    lvl *= mult
                    if sym == "^VIX":
                        lvl = 0.95 * lvl + 0.05 * 18.5
                    intraday_hi = lvl * hi_ratio
                    if intraday_hi > peak:
                        peak = intraday_hi
                peaks.append(peak)
            pcts = _percentiles(peaks)
            lines.append(
                f"- [Intraday Max Peak Monte Carlo | {label} | Start={cur:.2f} | Horizon={horizon} trading days]:"
            )
            lines.append(
                "  Empirical Intraday Maximum: "
                + ", ".join(f"P{p}={pcts[p]:.2f}" for p in (10, 20, 40, 50, 60, 80, 90))
            )

    # 3. Single Asset Level Monte Carlo (O-U Mean-Reversion + RSI Exhaustion Guard + EWMA Vol Scaling)
    elif matched_assets:
        _, sym, label, is_crypto = matched_assets[0]
        bars = asset_bars.get(sym, [])
        qm = asset_quant.get(sym, {})
        if len(bars) >= 25:
            horizon = _estimate_horizon_trading_days(question_text, is_crypto=is_crypto)
            cur = bars[-1]["close"]
            ema20 = float(qm.get("ema20", cur))
            hurst = float(qm.get("hurst", 0.50))
            theta_ou = float(qm.get("theta_ou", 0.04))
            vol_scale = float(qm.get("vol_cluster_ratio", 1.0))
            is_oversold = bool(qm.get("is_oversold", False))
            is_overbought = bool(qm.get("is_overbought", False))

            # Effective O-U pull strength: activate mean-reversion pull toward EMA20 when RSI is exhausted or H < 0.48
            ou_pull = min(0.12, max(0.02, theta_ou)) if (is_oversold or is_overbought or hurst < 0.48) else 0.015

            is_rate = sym == "^TNX"
            if is_rate:
                raw_diffs = [bars[i]["close"] - bars[i - 1]["close"] for i in range(1, len(bars))]
                md = sum(raw_diffs) / len(raw_diffs)
                diffs = [(d - md) * vol_scale + 0.10 * md for d in raw_diffs]
                k = len(diffs)
                ends = []
                for _ in range(n_sims):
                    lvl = cur
                    for _ in range(horizon):
                        lvl += diffs[rng.randrange(k)] + ou_pull * (ema20 - lvl)
                    ends.append(max(0.1, lvl))
            else:
                raw_rets = [bars[i]["close"] / bars[i - 1]["close"] - 1.0 for i in range(1, len(bars))]
                mr = sum(raw_rets) / len(raw_rets)
                # When oversold (RSI < 33), block negative drift extrapolation; when overbought (RSI > 74), block positive drift
                eff_drift = 0.0 if (is_oversold and mr < 0) or (is_overbought and mr > 0) else 0.15 * mr
                rets = [(r - mr) * vol_scale + eff_drift for r in raw_rets]
                k = len(rets)
                ends = []
                for _ in range(n_sims):
                    lvl = cur
                    for _ in range(horizon):
                        step_ret = rets[rng.randrange(k)]
                        ou_adj = ou_pull * ((ema20 - lvl) / max(1e-8, lvl))
                        lvl *= max(0.2, 1.0 + step_ret + ou_adj)
                    ends.append(max(1e-4, lvl))
            pcts = _percentiles(ends)
            lines.append(
                f"- [O-U & EWMA Regime-Aware Monte Carlo | {label} | Start={cur:.4f} | EMA20={ema20:.4f} | "
                f"Horizon={horizon} trading days | O-U Pull={ou_pull:.3f}]:"
            )
            lines.append(
                "  Empirical Ending Value: "
                + ", ".join(f"P{p}={pcts[p]:.4f}" for p in (10, 20, 40, 50, 60, 80, 90))
            )

    # 4. Official FRED Series + Drift-Shrunk Bootstrap Monte Carlo
    for sid, label, _ in matched_fred[:2]:
        rows = fetch_fred_series(sid, limit=120)
        if len(rows) >= 12:
            last_dt, last_val = rows[-1]
            prev_dt, prev_val = rows[-6] if len(rows) >= 6 else rows[0]
            lines.append(
                f"- [FRED Official] {label} ({sid}) latest={last_val:.3f} ({last_dt}) | "
                f"5-obs ago={prev_val:.3f} ({prev_dt}) | diff={last_val - prev_val:+.3f}"
            )
            try:
                d_last = datetime.strptime(last_dt, "%Y-%m-%d")
                d_prev = datetime.strptime(rows[-2][0], "%Y-%m-%d")
                step_days = max(1, (d_last - d_prev).days)
            except ValueError:
                step_days = 1
            horizon_steps = _estimate_horizon_trading_days(question_text, is_crypto=False)
            if step_days >= 5:
                horizon_steps = max(1, round(horizon_steps / 5))
            raw_diffs = [rows[i][1] - rows[i - 1][1] for i in range(1, len(rows))]
            md = sum(raw_diffs) / len(raw_diffs)
            diffs = [d - 0.85 * md for d in raw_diffs]
            k = len(diffs)
            ends = []
            for _ in range(n_sims):
                lvl = last_val
                for _ in range(horizon_steps):
                    lvl += diffs[rng.randrange(k)]
                ends.append(max(0.0, lvl))
            pcts = _percentiles(ends)
            lines.append(
                f"  [FRED Bootstrap Monte Carlo | {sid} | {horizon_steps} obs horizon]: "
                + ", ".join(f"P{p}={pcts[p]:.3f}" for p in (10, 20, 40, 50, 60, 80, 90))
            )

    return "\n".join(lines) if len(lines) > 1 else ""


def _extract_search_keywords(question_text: str, max_words: int = 6) -> str:
    cleaned = re.sub(r"\([^)]*\)", " ", question_text)
    cleaned = re.sub(r"[^a-zA-Z0-9&%$+\-\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if len(t) >= 2 and t.lower() not in STOPWORDS]
    return " ".join(tokens[:max_words]) if tokens else question_text[:60]


def fetch_polymarket_odds(question_text: str) -> str:
    query = _extract_search_keywords(question_text, max_words=4)
    if len(query) < 3:
        return ""
    q_tokens = {w.lower() for w in query.split() if len(w) >= 3}
    min_overlap = min(2, len(q_tokens)) if q_tokens else 1
    lines: list[str] = []
    url = f"https://gamma-api.polymarket.com/public-search?q={urllib.parse.quote(query)}&limit_per_type=6"
    txt = _http_get_text(url, timeout=8)
    if not txt:
        return ""
    try:
        data = json.loads(txt)
        events = data.get("events") or []
        scored: list[tuple[int, float, str]] = []
        for ev in events[:5]:
            ev_title = str(ev.get("title") or "")
            for m in (ev.get("markets") or [])[:12]:
                if m.get("closed") is True:
                    continue
                mq = str(m.get("question") or ev_title)
                hay = f"{ev_title} {mq}".lower()
                overlap = sum(1 for tok in q_tokens if tok in hay)
                if overlap < min_overlap:
                    continue
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
                if vol < 100:
                    continue
                outcomes = m.get("outcomes") or []
                prices = m.get("outcomePrices") or []
                if isinstance(outcomes, str):
                    try:
                        outcomes = json.loads(outcomes)
                    except Exception:
                        outcomes = []
                if isinstance(prices, str):
                    try:
                        prices = json.loads(prices)
                    except Exception:
                        prices = []
                pairs = []
                for o, p in zip(outcomes, prices):
                    try:
                        pairs.append(f"{o}={float(p)*100:.1f}%")
                    except (ValueError, TypeError):
                        pass
                if not pairs:
                    continue
                scored.append((overlap, vol, f"- [Polymarket | Vol=${vol:,.0f}] {mq}: {', '.join(pairs[:6])}"))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for _, _, line in scored[:8]:
            lines.append(line)
    except Exception:
        return ""
    if not lines:
        return ""
    return "=== LIVE POLYMARKET PREDICTION MARKET ODDS ===\n" + "\n".join(lines)


def fetch_live_news_osint(question_text: str) -> str:
    query = _extract_search_keywords(question_text, max_words=6)
    hits: list[str] = []
    seen_titles: set[str] = set()
    for suffix in ["when:14d", ""]:
        if len(hits) >= 8:
            break
        q_full = f"{query} {suffix}".strip()
        rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q_full)}&hl=en-US&gl=US&ceid=US:en"
        xml_txt = _http_get_text(rss_url, timeout=8)
        if not xml_txt:
            continue
        try:
            root = ET.fromstring(xml_txt)
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                source = (item.findtext("source") or "").strip()
                norm = title.lower()[:70]
                if not title or norm in seen_titles:
                    continue
                seen_titles.add(norm)
                hits.append(f"- [{pub[:16]} | {source or 'News'}] {title}")
                if len(hits) >= 10:
                    break
        except Exception:
            continue

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        data = _http_post_json(
            "https://api.tavily.com/search",
            {"api_key": tavily_key, "query": query, "search_depth": "basic", "max_results": 5, "days": 14},
            timeout=10,
        )
        if isinstance(data, dict):
            for res in (data.get("results") or [])[:5]:
                title = str(res.get("title") or "").strip()
                snippet = str(res.get("content") or "").replace("\n", " ").strip()[:240]
                if title:
                    hits.append(f"- [Tavily Web] {title}: {snippet}")

    if not hits:
        return ""
    return "=== LIVE MULTI-SOURCE NEWS OSINT (LAST 14 DAYS) ===\n" + "\n".join(hits[:12])


def build_uncelim_research_dossier(
    question_text: str,
    background_info: str = "",
    resolution_criteria: str = "",
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    combined_hint = f"{question_text}\n{resolution_criteria[:400]}"
    sections: list[str] = [f"UncelimAll Live Research Dossier (Fetched: {now_str})"]

    quant_block = run_uncelim_quant_block(combined_hint)
    if quant_block:
        sections.append(quant_block)

    poly_block = fetch_polymarket_odds(question_text)
    if poly_block:
        sections.append(poly_block)

    news_block = fetch_live_news_osint(question_text)
    if news_block:
        sections.append(news_block)

    if len(sections) == 1:
        sections.append(
            "No live external feed matched automatically; rely carefully on outside-view historical base rates and resolution criteria."
        )
    return "\n\n".join(sections)


def parse_percentiles_robust(
    reasoning: str,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    open_lower_bound: bool = True,
    open_upper_bound: bool = True,
) -> list[tuple[float, float]]:
    """
    Deterministic regex extractor for 'Percentile 10: XX ... Percentile 90: XX'
    returning strictly monotonic (percentile_decimal, value) pairs so numeric
    forecasts never crash on LLM structured-output formatting hiccups.
    """
    pattern = re.compile(
        r"Percentile[ \t]+(\d{1,2})[ \t]*[:=\-][ \t]*(?:[\$€£][ \t]*)?([+-]?\d[\d,]*(?:\.\d+)?)",
        re.IGNORECASE,
    )
    found: dict[int, float] = {}
    for m in pattern.finditer(reasoning or ""):
        p_int = int(m.group(1))
        if p_int not in (1, 5, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95, 99):
            continue
        raw_num = m.group(2).replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        found[p_int] = val

    if len(found) < 4:
        return []

    ordered = sorted(found.items(), key=lambda x: x[0])
    span = (
        abs(upper_bound - lower_bound)
        if lower_bound is not None and upper_bound is not None and upper_bound > lower_bound
        else max(1.0, abs(ordered[-1][1] - ordered[0][1]), abs(ordered[0][1]) * 0.05)
    )
    eps = max(1e-6, span * 1e-4)

    fixed: list[tuple[float, float]] = []
    for p_int, val in ordered:
        v = val
        if lower_bound is not None and not open_lower_bound and v <= lower_bound:
            v = lower_bound + eps
        if upper_bound is not None and not open_upper_bound and v >= upper_bound:
            v = upper_bound - eps
        if fixed and v <= fixed[-1][1]:
            v = fixed[-1][1] + eps
        fixed.append((p_int / 100.0, v))

    if upper_bound is not None and not open_upper_bound and fixed[-1][1] >= upper_bound:
        top = upper_bound - eps
        n = len(fixed)
        if lower_bound is not None and not open_lower_bound:
            bot = lower_bound + eps
            step = (top - bot) / max(1, n + 1)
            fixed = [(fixed[i][0], bot + step * (i + 1)) for i in range(n)]
        else:
            for i in range(n - 1, -1, -1):
                cap = top - (n - 1 - i) * eps
                if fixed[i][1] > cap:
                    fixed[i] = (fixed[i][0], cap)

    return fixed
