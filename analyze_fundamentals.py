"""
analyze_fundamentals.py — Genuine Growth vs. Cyclical Peak Detector

For a given ticker, analyses 20 quarters of EPS and Revenue to determine
whether the stock is a genuine growth compounder or a cyclical stock trading
near peak earnings.

Also checks:
  - Operating leverage collapse (EBITDA/OpIncome growing slower than revenue)
  - Margin compression (Gross & Operating margin trends)
  - Next-quarter guidance for incoming acceleration/deceleration

Usage:
    python analyze_fundamentals.py NVDA
    python analyze_fundamentals.py NVDA AAPL MSFT
    python analyze_fundamentals.py NVDA --quarters 28 --no-plot
"""

import os
import sys
import argparse
import datetime as dt
import warnings

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import yfinance as yf

# Force UTF-8 stdout on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Dark theme palette (matches top_stocks.py) ──────────────────────────────
BG           = "#0D1117"
BG_LIGHT     = "#161B22"
BORDER       = "#30363D"
GRID         = "#21262D"
TEXT_DIM     = "#8B949E"
TEXT_MID     = "#C9D1D9"
TEXT_BRIGHT  = "#F0F6FC"
ACCENT_BLUE  = "#58A6FF"
ACCENT_GREEN = "#3FB950"
ACCENT_RED   = "#F85149"
ACCENT_ORANGE = "#F0883E"
ACCENT_GOLD  = "#FFD700"

OUT_DIR = "output"
QUARTERS_NEEDED = 20  # 5 years


# ═══════════════════════════════════════════════════════════════════════════════
# Section A — Data Fetching (SEC EDGAR + yfinance for estimates)
# ═══════════════════════════════════════════════════════════════════════════════

SEC_HEADERS = {"User-Agent": "GrowthAnalyzer/1.0 research@example.com"}
_CIK_CACHE = {}


def _lookup_cik(ticker):
    """Resolve ticker → CIK via SEC company_tickers.json (cached)."""
    if not _CIK_CACHE:
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=SEC_HEADERS, timeout=15)
        r.raise_for_status()
        for v in r.json().values():
            _CIK_CACHE[v["ticker"].upper()] = v["cik_str"]
    return _CIK_CACHE.get(ticker.upper())


def _extract_quarterly(facts, concept, unit_key="USD", instant=False):
    """Extract single-quarter values from SEC EDGAR companyfacts.

    For duration concepts (income statement, cash flow):
      10-Q filings report single quarters directly (70-110 day periods).
      10-K filings report the full fiscal year (~360 days). Q4 is derived
      as: FY total - (Q1 + Q2 + Q3) for each fiscal year.

    For instant concepts (balance sheet — equity, debt, AR, etc.):
      Each entry is a point-in-time snapshot with only an end date.
      We keep one value per quarter-end, preferring 10-Q/10-K filings.

    Returns list of (end_date, value) sorted by date, deduplicated.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    if concept not in us_gaap:
        return []

    units = us_gaap[concept].get("units", {})
    entries = units.get(unit_key, [])

    if instant:
        # Balance sheet items: point-in-time, no start date.
        # Deduplicate by end-date, prefer 10-K/10-Q filings over others.
        by_end = {}
        for d in entries:
            end = pd.Timestamp(d.get("end", ""))
            if pd.isna(end):
                continue
            form = d.get("form", "")
            # Prefer actual filings over restatements
            priority = 2 if form == "10-K" else (1 if form == "10-Q" else 0)
            existing = by_end.get(end)
            if existing is None or priority >= existing[0]:
                by_end[end] = (priority, d["val"])
        result = {end: val for end, (_, val) in by_end.items()}
        return sorted(result.items(), key=lambda x: x[0])

    quarterly = []   # single-quarter entries (from 10-Q or 10-K breakdowns)
    annual = []      # full-year entries (from 10-K)

    for d in entries:
        start = pd.Timestamp(d.get("start", ""))
        end = pd.Timestamp(d.get("end", ""))
        if pd.isna(start) or pd.isna(end):
            continue
        days = (end - start).days
        if 70 <= days <= 110:
            quarterly.append((start, end, d["val"]))
        elif 350 <= days <= 380:
            annual.append((start, end, d["val"]))

    # Deduplicate quarterly by end-date, keep last
    q_by_end = {}
    for start, end, val in sorted(quarterly, key=lambda x: x[1]):
        q_by_end[end] = (start, val)

    # Deduplicate annual by end-date, keep last
    a_by_end = {}
    for start, end, val in sorted(annual, key=lambda x: x[1]):
        a_by_end[end] = (start, val)

    # Derive Q4 from annual - sum(Q1,Q2,Q3) for each fiscal year
    for fy_end, (fy_start, fy_val) in a_by_end.items():
        # Find Q1, Q2, Q3 that fall within this fiscal year
        q_in_fy = []
        for q_end, (q_start, q_val) in q_by_end.items():
            if q_start >= fy_start and q_end <= fy_end:
                q_in_fy.append((q_end, q_val))
        if len(q_in_fy) == 3:
            # Q4 = FY - Q1 - Q2 - Q3
            q_sum = sum(v for _, v in q_in_fy)
            q4_val = fy_val - q_sum
            # Q4 end date = fiscal year end date
            if fy_end not in q_by_end:
                q_by_end[fy_end] = (max(q_in_fy, key=lambda x: x[0])[0], q4_val)

    # Build final result
    result = {}
    for end, (start, val) in q_by_end.items():
        result[end] = val
    return sorted(result.items(), key=lambda x: x[0])


def fetch_quarterly_data(ticker, n_quarters=QUARTERS_NEEDED):
    """Fetch quarterly EPS, Revenue, FCF, EBITDA, OpIncome, Gross Profit from
    SEC EDGAR, and analyst estimates from yfinance.

    Returns (hist_df, estimates_dict) or (None, None) on failure.
    """
    try:
        # ── Step 1: Resolve CIK ──
        cik = _lookup_cik(ticker)
        if not cik:
            print(f"  [{ticker}] CIK not found in SEC database.")
            return None, None

        # ── Step 2: Fetch companyfacts ──
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
        r = requests.get(url, headers=SEC_HEADERS, timeout=30)
        r.raise_for_status()
        facts = r.json()

        # ── Step 3: Extract quarterly series ──
        # Revenue — pick the concept with the most recent data
        rev_candidates = [
            _extract_quarterly(facts, "Revenues"),
            _extract_quarterly(facts, "RevenueFromContractWithCustomerExcludingAssessedTax"),
            _extract_quarterly(facts, "RevenueFromContractWithCustomerIncludingAssessedTax"),
            _extract_quarterly(facts, "SalesRevenueNet"),
            _extract_quarterly(facts, "SalesRevenueGoodsNet"),
        ]
        # Pick candidate with the most recent end date
        rev_q = []
        for cand in rev_candidates:
            if cand and (not rev_q or cand[-1][0] > rev_q[-1][0]):
                rev_q = cand
        if not rev_q:
            print(f"  [{ticker}] No quarterly revenue data found in SEC EDGAR.")
            return None, None

        # EPS (Diluted)
        eps_q = (_extract_quarterly(facts, "EarningsPerShareDiluted", "USD/shares") or
                 _extract_quarterly(facts, "EarningsPerShareBasic", "USD/shares"))

        # Net Income (fallback for EPS)
        ni_q = (_extract_quarterly(facts, "NetIncomeLoss") or
                _extract_quarterly(facts, "NetIncomeLossAvailableToCommonStockholdersBasic"))

        # Operating Income
        opinc_q = (_extract_quarterly(facts, "OperatingIncomeLoss") or
                   _extract_quarterly(facts, "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"))

        # Gross Profit
        gp_q = _extract_quarterly(facts, "GrossProfit")

        # EBITDA (rare in EDGAR, usually must compute)
        ebitda_q = _extract_quarterly(facts, "EBITDA")

        # D&A for computing EBITDA if not available
        # Pick the candidate with the most recent data (some concepts go stale)
        da_candidates = [
            _extract_quarterly(facts, "DepreciationAndAmortization"),
            _extract_quarterly(facts, "DepreciationDepletionAndAmortization"),
            _extract_quarterly(facts, "Depreciation"),
        ]
        da_q = max(
            (c for c in da_candidates if c),
            key=lambda pairs: max(d for d, _ in pairs),
            default=[],
        ) or None

        # Free Cash Flow components
        cfo_q = (_extract_quarterly(facts, "NetCashProvidedByOperatingActivities") or
                 _extract_quarterly(facts, "NetCashProvidedByUsedInOperatingActivities") or
                 _extract_quarterly(facts, "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations") or
                 _extract_quarterly(facts, "CashProvidedByOperatingActivities"))
        capex_q = (_extract_quarterly(facts, "PaymentsToAcquirePropertyPlantAndEquipment") or
                   _extract_quarterly(facts, "PaymentsToAcquireProductiveAssets") or
                   _extract_quarterly(facts, "CapitalExpendituresIncurredButNotYetPaid"))

        # Accounts Receivable (for DSO) — balance sheet instant
        ar_q = (_extract_quarterly(facts, "AccountsReceivableNetCurrent", instant=True) or
                _extract_quarterly(facts, "AccountsReceivableNet", instant=True) or
                _extract_quarterly(facts, "ReceivablesNetCurrent", instant=True))

        # Current Assets & Liabilities (for working capital) — balance sheet instant
        ca_q = _extract_quarterly(facts, "AssetsCurrent", instant=True)
        cl_q = _extract_quarterly(facts, "LiabilitiesCurrent", instant=True)

        # Total Assets & Equity (for ROIC) — balance sheet instant
        total_assets_q = _extract_quarterly(facts, "Assets", instant=True)
        total_equity_q = (_extract_quarterly(facts, "StockholdersEquity", instant=True) or
                          _extract_quarterly(facts, "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", instant=True))
        total_debt_q = (_extract_quarterly(facts, "LongTermDebt", instant=True) or
                        _extract_quarterly(facts, "LongTermDebtNoncurrent", instant=True) or
                        _extract_quarterly(facts, "DebtLongtermAndShorttermCombinedAmount", instant=True))
        cash_q = (_extract_quarterly(facts, "CashAndCashEquivalentsAtCarryingValue", instant=True) or
                  _extract_quarterly(facts, "CashCashEquivalentsAndShortTermInvestments", instant=True))

        # ── Step 4: Build DataFrame ──
        def _to_series(pairs, name):
            if not pairs:
                return None
            s = pd.Series(dict(pairs), name=name)
            s.index = pd.to_datetime(s.index)
            return s.sort_index()

        revenue = _to_series(rev_q, "revenue")
        eps = _to_series(eps_q, "eps")
        net_income = _to_series(ni_q, "net_income")
        op_income = _to_series(opinc_q, "op_income")
        gross_profit = _to_series(gp_q, "gross_profit")
        ebitda = _to_series(ebitda_q, "ebitda")
        da = _to_series(da_q, "da")
        cfo = _to_series(cfo_q, "cfo")
        capex = _to_series(capex_q, "capex")
        ar = _to_series(ar_q, "accounts_receivable")
        current_assets = _to_series(ca_q, "current_assets")
        current_liabilities = _to_series(cl_q, "current_liabilities")
        total_assets = _to_series(total_assets_q, "total_assets")
        total_equity = _to_series(total_equity_q, "total_equity")
        total_debt = _to_series(total_debt_q, "total_debt")
        cash = _to_series(cash_q, "cash")

        # If no EPS, compute from Net Income / shares
        if eps is None and net_income is not None:
            try:
                tk = yf.Ticker(ticker)
                shares = tk.info.get("sharesOutstanding")
                if shares:
                    eps = net_income / shares
                    eps.name = "eps"
            except Exception:
                pass

        if eps is None:
            print(f"  [{ticker}] Cannot find or compute EPS.")
            return None, None

        # Compute EBITDA if not directly available or mostly NaN
        ebitda_usable = (ebitda is not None and
                         ebitda.notna().sum() >= max(4, len(revenue) * 0.5))
        if not ebitda_usable and op_income is not None and da is not None:
            common = op_income.index.intersection(da.index)
            if len(common) >= 4:
                ebitda = (op_income.loc[common] + da.loc[common].abs())
                ebitda.name = "ebitda"

        # ── Assemble on common dates ──
        data = {"revenue": revenue, "eps": eps}
        if ebitda is not None:
            data["ebitda"] = ebitda
        if op_income is not None:
            data["op_income"] = op_income
        if gross_profit is not None:
            data["gross_profit"] = gross_profit
        if net_income is not None:
            data["net_income"] = net_income
        if cfo is not None:
            data["cfo"] = cfo
        if capex is not None:
            data["capex"] = capex
        if ar is not None:
            data["accounts_receivable"] = ar
        if current_assets is not None:
            data["current_assets"] = current_assets
        if current_liabilities is not None:
            data["current_liabilities"] = current_liabilities
        if total_assets is not None:
            data["total_assets"] = total_assets
        if total_equity is not None:
            data["total_equity"] = total_equity
        if total_debt is not None:
            data["total_debt"] = total_debt
        if cash is not None:
            data["cash"] = cash

        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        # Drop rows where all core metrics are NaN
        df = df.dropna(subset=["revenue", "eps"], how="all")
        df = df.tail(n_quarters)

        if len(df) < 5:
            print(f"  [{ticker}] Only {len(df)} quarters available (need >= 5).")
            return None, None

        if len(df) < 8:
            print(f"  [{ticker}] Note: only {len(df)} quarters — some metrics will be limited.")

        # ── Step 5: Analyst Estimates from yfinance (guidance proxy) ──
        estimates = _fetch_estimates(ticker)

        return df, estimates

    except Exception as e:
        print(f"  [{ticker}] Fetch error: {e}")
        return None, None


def _fetch_estimates(ticker):
    """Fetch analyst estimates from yfinance for guidance signals."""
    estimates = {}
    try:
        tk = yf.Ticker(ticker)

        try:
            ee = tk.earnings_estimate
            if ee is not None and not ee.empty and "avg" in ee.columns:
                if "0q" in ee.index:
                    estimates["eps_current_q"] = ee.loc["0q", "avg"]
                if "+1q" in ee.index:
                    estimates["eps_next_q"] = ee.loc["+1q", "avg"]
        except Exception:
            pass

        try:
            re_ = tk.revenue_estimate
            if re_ is not None and not re_.empty and "avg" in re_.columns:
                if "0q" in re_.index:
                    estimates["rev_current_q"] = re_.loc["0q", "avg"]
                if "+1q" in re_.index:
                    estimates["rev_next_q"] = re_.loc["+1q", "avg"]
        except Exception:
            pass

        try:
            ge = tk.growth_estimates
            if ge is not None and not ge.empty:
                if ticker.upper() in ge.columns:
                    col = ge[ticker.upper()]
                    for idx in col.index:
                        estimates[f"growth_{idx}"] = col[idx]
        except Exception:
            pass

        # Market cap for P/S calculation
        try:
            info = tk.info
            if info:
                mcap = info.get("marketCap")
                if mcap:
                    estimates["market_cap"] = mcap
        except Exception:
            pass

    except Exception:
        pass
    return estimates


# ═══════════════════════════════════════════════════════════════════════════════
# Section B — Mathematical Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def compute_yoy_growth(series):
    """Compute YoY growth: (Q / Q_same_quarter_last_year - 1) * 100.
    Returns Series with NaN for first 4 quarters."""
    result = pd.Series(np.nan, index=series.index)
    values = series.values
    for i in range(4, len(values)):
        if pd.notna(values[i]) and pd.notna(values[i - 4]) and values[i - 4] != 0:
            result.iloc[i] = (values[i] / values[i - 4] - 1) * 100
    return result


def compute_trend_r2(growth_series):
    """Linear regression on growth rates. High R² = genuine trend."""
    g = growth_series.dropna().values
    if len(g) < 4:
        return {"r2": np.nan, "slope_pct_per_qtr": np.nan, "accelerating": None}
    x = np.arange(len(g))
    slope, intercept, r, p, se = stats.linregress(x, g)
    return {
        "r2": r ** 2,
        "slope_pct_per_qtr": slope,
        "accelerating": slope > 0,
    }


def compute_cv(growth_series):
    """Coefficient of Variation of growth rates. Low = consistent grower."""
    g = growth_series.dropna()
    if len(g) < 4:
        return {"cv": np.nan, "mean_growth": np.nan, "std_growth": np.nan}
    mean = g.mean()
    std = g.std()
    cv = std / abs(mean) if abs(mean) > 1.0 else np.nan
    return {"cv": cv, "mean_growth": mean, "std_growth": std}


def compute_peak_zscore(raw_series):
    """Z-score of current level vs. historical distribution."""
    vals = raw_series.dropna()
    if len(vals) < 4:
        return {"zscore": np.nan, "current": np.nan}
    z = (vals.iloc[-1] - vals.mean()) / vals.std() if vals.std() > 0 else 0.0
    return {"zscore": z, "current": vals.iloc[-1], "hist_mean": vals.mean()}


def compute_deceleration(growth_series):
    """Is growth decelerating? Compare recent 4 qtrs to prior 4 qtrs."""
    g = growth_series.dropna().values
    if len(g) < 6:
        return {"decelerating": None, "decel_magnitude": np.nan, "slope_last8": np.nan}

    recent = g[-4:].mean() if len(g) >= 4 else g[-len(g) // 2:].mean()
    prior = g[-8:-4].mean() if len(g) >= 8 else g[: len(g) // 2].mean()
    decel_mag = recent - prior

    last8 = g[-8:] if len(g) >= 8 else g
    x = np.arange(len(last8))
    slope, *_ = stats.linregress(x, last8)

    return {
        "decelerating": recent < prior,
        "decel_magnitude": decel_mag,
        "slope_last8": slope,
    }


def compute_autocorrelation(growth_series):
    """ACF at lag 1 and lag 4. Negative ACF(4) = cyclical mean-reversion."""
    g = growth_series.dropna().values
    if len(g) < 8:
        return {"acf_lag1": np.nan, "acf_lag4": np.nan}

    def _acf(x, lag):
        x = x - x.mean()
        denom = (x * x).sum()
        if denom == 0:
            return 0.0
        return (x[lag:] * x[:-lag]).sum() / denom

    return {"acf_lag1": _acf(g, 1), "acf_lag4": _acf(g, 4)}


def compute_qoq_growth(series):
    """Compute QoQ sequential growth: (Q / Q_previous - 1) * 100."""
    result = pd.Series(np.nan, index=series.index)
    values = series.values
    for i in range(1, len(values)):
        if pd.notna(values[i]) and pd.notna(values[i - 1]) and values[i - 1] != 0:
            result.iloc[i] = (values[i] / values[i - 1] - 1) * 100
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Section B2 — Rolling & Institutional Metrics
# ═══════════════════════════════════════════════════════════════════════════════

_ROLL_WINDOW = 8  # 8 quarters = 2 years


def compute_rolling_metrics(data):
    """Compute all rolling/institutional metrics from raw EPS & Revenue series.

    Returns a dict keyed by metric name, each containing sub-dicts for 'eps'
    and 'revenue' where applicable, plus cross-metric signals.
    """
    rm = {}

    eps_raw = data["eps"].dropna() if "eps" in data.columns else pd.Series(dtype=float)
    rev_raw = data["revenue"].dropna() if "revenue" in data.columns else pd.Series(dtype=float)

    for name, series in [("eps", eps_raw), ("revenue", rev_raw)]:
        if len(series) < _ROLL_WINDOW:
            rm[name] = None
            continue

        m = {}
        roll_avg = series.rolling(_ROLL_WINDOW, min_periods=4).mean()

        # ── 1. Rolling YoY Growth ──
        # 8Q avg now vs 8Q avg 4 quarters ago
        # Guard: YoY % is meaningless when either avg is negative (e.g. EPS
        # transitioning from loss to profit) or near-zero (base effect).
        roll_yoy = pd.Series(np.nan, index=series.index)
        for i in range(4, len(roll_avg)):
            cur = roll_avg.iloc[i]
            prev = roll_avg.iloc[i - 4]
            if pd.notna(cur) and pd.notna(prev) and prev != 0:
                # Skip if either value is negative (% change is not interpretable)
                if cur < 0 or prev < 0:
                    continue
                # Skip if denominator is tiny relative to numerator (base effect)
                if abs(prev) < abs(cur) * 0.01:
                    continue
                roll_yoy.iloc[i] = (cur / prev - 1) * 100
        m["rolling_yoy"] = roll_yoy
        valid_ryoy = roll_yoy.dropna()
        m["rolling_yoy_latest"] = float(valid_ryoy.iloc[-1]) if len(valid_ryoy) > 0 else np.nan

        # ── 2. Slope of Rolling Avg ──
        # Linear regression slope over last 8 points of the rolling avg
        valid_roll = roll_avg.dropna()
        if len(valid_roll) >= 4:
            window = valid_roll.iloc[-_ROLL_WINDOW:] if len(valid_roll) >= _ROLL_WINDOW else valid_roll
            x = np.arange(len(window))
            slope, intercept, r, p, se = stats.linregress(x, window.values)
            m["roll_slope"] = slope
            m["roll_slope_r2"] = r ** 2
            m["roll_slope_pval"] = p
            # Normalize: slope as % of current rolling avg
            cur_avg = float(valid_roll.iloc[-1])
            m["roll_slope_pct"] = (slope / abs(cur_avg) * 100) if cur_avg != 0 else np.nan
        else:
            m["roll_slope"] = np.nan
            m["roll_slope_r2"] = np.nan
            m["roll_slope_pval"] = np.nan
            m["roll_slope_pct"] = np.nan

        # ── 3. Trend Break Detection (Chow-like structural break) ──
        # Test: does splitting the rolling avg at each point yield significantly
        # different regressions? Report the most likely break point.
        valid_roll_vals = valid_roll.values
        if len(valid_roll_vals) >= 8:
            best_f = 0.0
            best_break = -1
            n = len(valid_roll_vals)
            x_full = np.arange(n)
            # Full model RSS
            slope_f, int_f, _, _, _ = stats.linregress(x_full, valid_roll_vals)
            rss_full = np.sum((valid_roll_vals - (int_f + slope_f * x_full)) ** 2)

            for bp in range(4, n - 3):  # need >=4 points on each side
                x1, y1 = x_full[:bp], valid_roll_vals[:bp]
                x2, y2 = x_full[bp:], valid_roll_vals[bp:]
                s1, i1, _, _, _ = stats.linregress(x1, y1)
                s2, i2, _, _, _ = stats.linregress(x2, y2)
                rss1 = np.sum((y1 - (i1 + s1 * x1)) ** 2)
                rss2 = np.sum((y2 - (i2 + s2 * x2)) ** 2)
                rss_split = rss1 + rss2
                # F-statistic for Chow test
                k = 2  # parameters per segment (slope + intercept)
                denom = rss_split / (n - 2 * k) if (n - 2 * k) > 0 else 1e-10
                if denom > 0:
                    f_stat = ((rss_full - rss_split) / k) / denom
                    if f_stat > best_f:
                        best_f = f_stat
                        best_break = bp

            if best_break >= 0:
                # F critical ~3.0 for df1=2, df2>10 at 5%
                m["trend_break_idx"] = best_break
                m["trend_break_date"] = str(valid_roll.index[best_break].date()) if best_break < len(valid_roll) else None
                m["trend_break_fstat"] = best_f
                m["trend_break_significant"] = best_f > 3.0
                # Slopes before and after break, normalized as %/qtr of segment mean
                x_pre = np.arange(best_break)
                x_post = np.arange(len(valid_roll_vals) - best_break)
                s_pre, *_ = stats.linregress(x_pre, valid_roll_vals[:best_break])
                s_post, *_ = stats.linregress(x_post, valid_roll_vals[best_break:])
                mean_pre = np.mean(valid_roll_vals[:best_break])
                mean_post = np.mean(valid_roll_vals[best_break:])
                m["trend_break_slope_pre"] = (s_pre / abs(mean_pre) * 100) if mean_pre != 0 else np.nan
                m["trend_break_slope_post"] = (s_post / abs(mean_post) * 100) if mean_post != 0 else np.nan
            else:
                m["trend_break_significant"] = False
                m["trend_break_fstat"] = 0.0
                m["trend_break_date"] = None
                m["trend_break_slope_pre"] = np.nan
                m["trend_break_slope_post"] = np.nan
        else:
            m["trend_break_significant"] = False
            m["trend_break_fstat"] = 0.0
            m["trend_break_date"] = None
            m["trend_break_slope_pre"] = np.nan
            m["trend_break_slope_post"] = np.nan

        # ── 4. Rolling CV ──
        roll_std = series.rolling(_ROLL_WINDOW, min_periods=4).std()
        roll_cv = roll_std / roll_avg.abs()
        roll_cv = roll_cv.replace([np.inf, -np.inf], np.nan)
        m["rolling_cv"] = roll_cv
        valid_cv = roll_cv.dropna()
        m["rolling_cv_latest"] = float(valid_cv.iloc[-1]) if len(valid_cv) > 0 else np.nan
        # CV trend: is volatility increasing or decreasing?
        if len(valid_cv) >= 4:
            x_cv = np.arange(len(valid_cv))
            cv_slope, *_ = stats.linregress(x_cv, valid_cv.values)
            m["rolling_cv_trend"] = "INCREASING" if cv_slope > 0.005 else "DECREASING" if cv_slope < -0.005 else "STABLE"
        else:
            m["rolling_cv_trend"] = None

        # ── 5. Beat Streak ──
        # Count consecutive quarters where actual > rolling avg
        streak = 0
        max_streak = 0
        beat_count = 0
        total_compared = 0
        for i in range(len(series)):
            if pd.notna(roll_avg.iloc[i]) and pd.notna(series.iloc[i]):
                total_compared += 1
                if series.iloc[i] > roll_avg.iloc[i]:
                    streak += 1
                    beat_count += 1
                    max_streak = max(max_streak, streak)
                else:
                    streak = 0
        m["beat_streak_current"] = streak
        m["beat_streak_max"] = max_streak
        m["beat_rate"] = (beat_count / total_compared * 100) if total_compared > 0 else np.nan

        # ── 6. Seasonal Index ──
        # Average (Actual / 8Q avg) grouped by fiscal quarter
        ratio = series / roll_avg
        ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ratio) >= 8:
            quarter_map = ratio.index.quarter
            seasonal = {}
            for q in [1, 2, 3, 4]:
                vals = ratio[quarter_map == q]
                seasonal[f"Q{q}"] = float(vals.mean()) if len(vals) > 0 else 1.0
            m["seasonal_index"] = seasonal
            # Strongest and weakest quarters
            sorted_q = sorted(seasonal.items(), key=lambda x: x[1])
            m["seasonal_weakest"] = sorted_q[0]
            m["seasonal_strongest"] = sorted_q[-1]
        else:
            m["seasonal_index"] = None
            m["seasonal_weakest"] = None
            m["seasonal_strongest"] = None

        # ── 7. Rolling R² ──
        # R² of linear fit over trailing 8Q window, computed at each point
        roll_r2 = pd.Series(np.nan, index=series.index)
        for i in range(_ROLL_WINDOW, len(series) + 1):
            window = series.iloc[i - _ROLL_WINDOW:i].dropna()
            if len(window) >= 4:
                x = np.arange(len(window))
                _, _, r, _, _ = stats.linregress(x, window.values)
                roll_r2.iloc[i - 1] = r ** 2
        m["rolling_r2"] = roll_r2
        valid_r2 = roll_r2.dropna()
        m["rolling_r2_latest"] = float(valid_r2.iloc[-1]) if len(valid_r2) > 0 else np.nan
        m["rolling_r2_mean"] = float(valid_r2.mean()) if len(valid_r2) > 0 else np.nan

        # ── 8. Forecast Error Decay ──
        # MAE of N-Q rolling avg as predictor of next actual, for N=4 and N=8
        for win in [4, 8]:
            if len(series) > win + 1:
                r_avg = series.rolling(win, min_periods=win).mean()
                errors = []
                for i in range(win, len(series) - 1):
                    pred = r_avg.iloc[i]
                    actual = series.iloc[i + 1]
                    if pd.notna(pred) and pd.notna(actual) and actual != 0:
                        errors.append(abs(pred - actual) / abs(actual) * 100)
                m[f"forecast_mae_{win}q"] = float(np.mean(errors)) if errors else np.nan
            else:
                m[f"forecast_mae_{win}q"] = np.nan
        # Which window is better predictor?
        mae4 = m.get("forecast_mae_4q", np.nan)
        mae8 = m.get("forecast_mae_8q", np.nan)
        if pd.notna(mae4) and pd.notna(mae8):
            m["optimal_window"] = "4Q" if mae4 < mae8 else "8Q"
        else:
            m["optimal_window"] = None

        # ── 10. Rolling Skewness ──
        # Full-history skewness of (actual - rolling avg) residuals
        residuals = (series - roll_avg).dropna()
        if len(residuals) >= 6:
            m["rolling_skewness"] = float(stats.skew(residuals.values))
        else:
            m["rolling_skewness"] = np.nan

        # Trailing 8Q windowed skewness — computed at each quarter
        roll_skew = pd.Series(np.nan, index=series.index)
        resid_series = series - roll_avg
        for i in range(_ROLL_WINDOW, len(series) + 1):
            window = resid_series.iloc[i - _ROLL_WINDOW:i].dropna()
            if len(window) >= 6:
                roll_skew.iloc[i - 1] = float(stats.skew(window.values))
        m["rolling_skew_series"] = roll_skew
        valid_rskew = roll_skew.dropna()
        m["rolling_skew_latest"] = float(valid_rskew.iloc[-1]) if len(valid_rskew) > 0 else np.nan

        rm[name] = m

    # ── 9. Growth Quality Ratio (cross-metric) ──
    # Uses rolling YoY when both are valid; falls back to rolling avg slope %
    # when EPS crosses zero (making YoY meaningless).
    if rm.get("eps") is not None and rm.get("revenue") is not None:
        eps_ryoy = rm["eps"].get("rolling_yoy_latest", np.nan)
        rev_ryoy = rm["revenue"].get("rolling_yoy_latest", np.nan)
        eps_slope_pct = rm["eps"].get("roll_slope_pct", np.nan)
        rev_slope_pct = rm["revenue"].get("roll_slope_pct", np.nan)

        # Prefer rolling YoY; fall back to slope %
        use_eps = eps_ryoy if pd.notna(eps_ryoy) else eps_slope_pct
        use_rev = rev_ryoy if pd.notna(rev_ryoy) else rev_slope_pct
        source = "rolling_yoy" if pd.notna(eps_ryoy) and pd.notna(rev_ryoy) else "slope_pct"

        if pd.notna(use_eps) and pd.notna(use_rev) and use_rev != 0:
            ratio_val = use_eps / use_rev
            if use_rev > 5 and use_eps > use_rev * 1.5:
                gq_label = "COST-DRIVEN"
            elif use_rev > 5 and abs(use_eps - use_rev) < use_rev * 0.5:
                gq_label = "REVENUE-DRIVEN"
            elif use_rev > 5 and use_eps < 0:
                gq_label = "MARGIN-EROSION"
            elif use_rev > 0 and use_eps > 0:
                gq_label = "EXPANDING"
            else:
                gq_label = "MIXED"
            rm["growth_quality"] = {
                "ratio": ratio_val,
                "label": gq_label,
                "eps_metric": use_eps,
                "rev_metric": use_rev,
                "source": source,
            }
        else:
            rm["growth_quality"] = {"ratio": np.nan, "label": "N/A",
                                     "eps_metric": use_eps, "rev_metric": use_rev,
                                     "source": source}
    else:
        rm["growth_quality"] = None

    return rm


# ═══════════════════════════════════════════════════════════════════════════════
# Section C — Operating Leverage & Margin Checks
# ═══════════════════════════════════════════════════════════════════════════════

def check_operating_leverage(data):
    """Is EBITDA/OpIncome growing slower than revenue for 2+ consecutive quarters?
    Returns dict with collapse detection results."""
    result = {
        "ebitda_collapse": None,
        "opinc_collapse": None,
        "ebitda_collapse_qtrs": 0,
        "opinc_collapse_qtrs": 0,
        "ebitda_growth": None,
        "opinc_growth": None,
        "rev_growth": None,
    }

    rev_yoy = compute_yoy_growth(data["revenue"])
    result["rev_growth"] = rev_yoy

    for metric, key_prefix in [("ebitda", "ebitda"), ("op_income", "opinc")]:
        if metric not in data.columns:
            continue
        metric_yoy = compute_yoy_growth(data[metric])
        result[f"{key_prefix}_growth"] = metric_yoy

        # Count consecutive quarters where metric growth < revenue growth
        valid_mask = rev_yoy.notna() & metric_yoy.notna()
        lag_behind = (metric_yoy < rev_yoy) & valid_mask

        # Count trailing consecutive True values
        consec = 0
        max_consec = 0
        for v in lag_behind.values:
            if v:
                consec += 1
                max_consec = max(max_consec, consec)
            else:
                consec = 0

        # Check the trailing streak specifically
        trailing_consec = 0
        for v in reversed(lag_behind.values):
            if v:
                trailing_consec += 1
            else:
                break

        result[f"{key_prefix}_collapse_qtrs"] = trailing_consec
        result[f"{key_prefix}_collapse"] = trailing_consec >= 2

    return result


def check_margin_compression(data):
    """Check for downward trend in Gross and Operating margins.
    Returns dict with margin series and trend analysis."""
    result = {
        "gross_margin": None,
        "op_margin": None,
        "gross_margin_declining": None,
        "op_margin_declining": None,
        "gross_margin_slope": np.nan,
        "op_margin_slope": np.nan,
    }

    rev = data["revenue"]

    if "gross_profit" in data.columns:
        gm = (data["gross_profit"] / rev * 100).dropna()
        result["gross_margin"] = gm
        if len(gm) >= 4:
            x = np.arange(len(gm))
            slope, *_ = stats.linregress(x, gm.values)
            result["gross_margin_slope"] = slope
            result["gross_margin_declining"] = slope < -0.1  # >0.1pp/qtr decline

    if "op_income" in data.columns:
        om = (data["op_income"] / rev * 100).dropna()
        result["op_margin"] = om
        if len(om) >= 4:
            x = np.arange(len(om))
            slope, *_ = stats.linregress(x, om.values)
            result["op_margin_slope"] = slope
            result["op_margin_declining"] = slope < -0.1

    return result


def compute_key_factors(data):
    """Compute key financial health factors:
    - Gross Margin trend (improving 1-2% annually?)
    - FCF conversion rate (CFO / Net Income, trending toward 100%?)
    - Operating Leverage Factor (EBITDA growth / Revenue growth, > 1.5?)
    - ROIC trend (rebounding?)
    - Working Capital Efficiency: DSO, WC Turnover, Cash Conversion Cycle
    """
    kf = {}

    # 1. Gross Margin annual improvement
    if "gross_profit" in data.columns and "revenue" in data.columns:
        gm = (data["gross_profit"] / data["revenue"] * 100).dropna()
        if len(gm) >= 8:
            # Compare trailing 4Q avg to prior 4Q avg
            recent_4q = gm.iloc[-4:].mean()
            prior_4q = gm.iloc[-8:-4].mean()
            kf["gm_recent"] = recent_4q
            kf["gm_prior"] = prior_4q
            kf["gm_annual_change"] = recent_4q - prior_4q
            kf["gm_improving"] = bool((recent_4q - prior_4q) >= 0.5)  # ~1-2% annual
        elif len(gm) >= 4:
            kf["gm_recent"] = gm.iloc[-4:].mean()
            kf["gm_annual_change"] = np.nan
            kf["gm_improving"] = None

    # 2. FCF Conversion Rate (CFO / Net Income)
    if "cfo" in data.columns and "net_income" in data.columns:
        ni = data["net_income"].dropna()
        cfo = data["cfo"].dropna()
        common = ni.index.intersection(cfo.index)
        if len(common) >= 4:
            ttm_ni = ni.loc[common].iloc[-4:].sum()
            ttm_cfo = cfo.loc[common].iloc[-4:].sum()
            if ttm_ni > 0:
                kf["fcf_conversion"] = (ttm_cfo / ttm_ni) * 100
                kf["fcf_conversion_good"] = bool(kf["fcf_conversion"] >= 80)
            else:
                kf["fcf_conversion"] = None
                kf["fcf_conversion_good"] = None

            # Trend: compare current TTM to prior TTM
            if len(common) >= 8:
                prev_ni = ni.loc[common].iloc[-8:-4].sum()
                prev_cfo = cfo.loc[common].iloc[-8:-4].sum()
                if prev_ni > 0:
                    kf["fcf_conversion_prev"] = (prev_cfo / prev_ni) * 100
                    kf["fcf_conversion_trending_up"] = bool(
                        (kf.get("fcf_conversion", 0) or 0) > (kf["fcf_conversion_prev"] or 0))

    # 3. Operating Leverage Factor (EBITDA growth / Revenue growth)
    if "ebitda" in data.columns and "revenue" in data.columns:
        rev_yoy = compute_yoy_growth(data["revenue"]).dropna()
        ebitda_yoy = compute_yoy_growth(data["ebitda"]).dropna()
        common = rev_yoy.index.intersection(ebitda_yoy.index)
        if len(common) >= 2:
            recent = common[-2:]
            avg_rev_g = rev_yoy.loc[recent].mean()
            avg_ebitda_g = ebitda_yoy.loc[recent].mean()
            if avg_rev_g > 0 and avg_ebitda_g > 0:
                kf["op_leverage_factor"] = avg_ebitda_g / avg_rev_g
                kf["op_leverage_good"] = bool(kf["op_leverage_factor"] >= 1.5)
            elif avg_rev_g > 0:
                kf["op_leverage_factor"] = avg_ebitda_g / avg_rev_g
                kf["op_leverage_good"] = False
            else:
                kf["op_leverage_factor"] = None
                kf["op_leverage_good"] = None

    # 4. ROIC (NOPAT / Invested Capital)
    if "op_income" in data.columns:
        oi = data["op_income"].dropna()
        # Approximate NOPAT = OpIncome * (1 - tax_rate), assume 21% effective
        tax_rate = 0.21
        if len(oi) >= 4:
            ttm_nopat = oi.iloc[-4:].sum() * (1 - tax_rate)

            # Invested Capital = Total Equity + Total Debt - Cash
            ic = None
            if "total_equity" in data.columns and "total_debt" in data.columns:
                eq = data["total_equity"].dropna()
                debt = data["total_debt"].dropna()
                cash_s = data["cash"].dropna() if "cash" in data.columns else pd.Series(dtype=float)
                if len(eq) >= 1 and len(debt) >= 1:
                    latest_eq = eq.iloc[-1]
                    latest_debt = debt.iloc[-1]
                    latest_cash = cash_s.iloc[-1] if len(cash_s) >= 1 else 0
                    ic = latest_eq + latest_debt - latest_cash

            if ic and ic > 0 and ic > abs(ttm_nopat) * 0.05:
                # Guard: skip if invested capital is implausibly small
                # (e.g. negative equity from buybacks making IC near zero)
                kf["roic"] = (ttm_nopat / ic) * 100
                # Trend: compute prior year ROIC
                if len(oi) >= 8:
                    prev_nopat = oi.iloc[-8:-4].sum() * (1 - tax_rate)
                    # Use prior equity/debt if available
                    if ("total_equity" in data.columns and
                            len(data["total_equity"].dropna()) >= 5):
                        eq_prev = data["total_equity"].dropna().iloc[-5]
                        debt_prev = (data["total_debt"].dropna().iloc[-5]
                                     if "total_debt" in data.columns and
                                     len(data["total_debt"].dropna()) >= 5 else 0)
                        cash_prev = (data["cash"].dropna().iloc[-5]
                                     if "cash" in data.columns and
                                     len(data["cash"].dropna()) >= 5 else 0)
                        ic_prev = eq_prev + debt_prev - cash_prev
                        if ic_prev > 0:
                            kf["roic_prev"] = (prev_nopat / ic_prev) * 100
                            kf["roic_rebounding"] = bool(kf["roic"] > kf.get("roic_prev", 0))

    # 5. Working Capital Efficiency
    # DSO = (Accounts Receivable / Revenue) * 91 days (quarterly)
    if "accounts_receivable" in data.columns and "revenue" in data.columns:
        ar = data["accounts_receivable"].dropna()
        rev = data["revenue"].dropna()
        common = ar.index.intersection(rev.index)
        if len(common) >= 4:
            dso_series = (ar.loc[common] / rev.loc[common]) * 91
            kf["dso_current"] = dso_series.iloc[-1]
            kf["dso_avg"] = dso_series.iloc[-4:].mean()
            if len(common) >= 8:
                kf["dso_prev_avg"] = dso_series.iloc[-8:-4].mean()
                kf["dso_trending_down"] = bool(kf["dso_avg"] < kf["dso_prev_avg"])

    # WC Turnover = Revenue / Working Capital (higher is better)
    if ("current_assets" in data.columns and "current_liabilities" in data.columns
            and "revenue" in data.columns):
        ca = data["current_assets"].dropna()
        cl = data["current_liabilities"].dropna()
        rev = data["revenue"].dropna()
        common = ca.index.intersection(cl.index).intersection(rev.index)
        if len(common) >= 4:
            wc = ca.loc[common] - cl.loc[common]
            # Avoid division by zero/negative WC
            valid = wc[wc > 0]
            if len(valid) >= 2:
                wc_turn = rev.loc[valid.index] / valid
                kf["wc_turnover_current"] = wc_turn.iloc[-1]
                if len(wc_turn) >= 4:
                    kf["wc_turnover_avg"] = wc_turn.iloc[-4:].mean()
                if len(wc_turn) >= 8:
                    kf["wc_turnover_prev"] = wc_turn.iloc[-8:-4].mean()
                    kf["wc_turnover_rebounding"] = bool(
                        kf.get("wc_turnover_avg", 0) > kf.get("wc_turnover_prev", 0))

    # 6. Sell Signals
    # Rev deceleration for 2+ quarters or below 25%
    if "revenue" in data.columns:
        rev_yoy = compute_yoy_growth(data["revenue"]).dropna()
        if len(rev_yoy) >= 3:
            last_3 = rev_yoy.iloc[-3:]
            kf["rev_growth_latest"] = rev_yoy.iloc[-1]
            kf["rev_decel_2q"] = bool(len(last_3) >= 3 and
                                   last_3.iloc[-1] < last_3.iloc[-2] < last_3.iloc[-3])
            kf["rev_below_25"] = bool(rev_yoy.iloc[-1] < 25)

    return kf


def check_guidance_signal(data, estimates):
    """Compare next-quarter estimates to trailing actuals to flag
    incoming acceleration or deceleration."""
    result = {
        "eps_guidance_signal": None,
        "rev_guidance_signal": None,
        "eps_implied_yoy": np.nan,
        "rev_implied_yoy": np.nan,
    }

    if not estimates:
        return result

    # EPS: compare estimate to same quarter last year actual.
    # Prefer 0q (current quarter about to be reported) — this is what
    # the user expects the "Est" bar to show.  Fall back to +1q only
    # if 0q is unavailable.
    # Comparable index: for 0q the same quarter last year is iloc[-4];
    # for +1q it is iloc[-3].
    eps_est = estimates.get("eps_current_q")
    eps_comp_idx = -4  # 0q comparable
    if eps_est is None or (isinstance(eps_est, float) and np.isnan(eps_est)):
        eps_est = estimates.get("eps_next_q")
        eps_comp_idx = -3  # +1q comparable
    if eps_est is not None and pd.notna(eps_est) and "eps" in data.columns:
        eps_vals = data["eps"].dropna()
        if len(eps_vals) >= abs(eps_comp_idx):
            comparable = eps_vals.iloc[eps_comp_idx]
            if comparable != 0 and pd.notna(comparable):
                implied_yoy = (eps_est / comparable - 1) * 100
                result["eps_implied_yoy"] = implied_yoy
                recent_yoy = compute_yoy_growth(data["eps"]).dropna()
                if len(recent_yoy) >= 1:
                    last_actual = recent_yoy.iloc[-1]
                    if implied_yoy > last_actual + 5:
                        result["eps_guidance_signal"] = "ACCELERATING"
                    elif implied_yoy < last_actual - 5:
                        result["eps_guidance_signal"] = "DECELERATING"
                    else:
                        result["eps_guidance_signal"] = "STABLE"

    # Revenue: same logic — prefer 0q, fall back to +1q
    rev_est = estimates.get("rev_current_q")
    rev_comp_idx = -4
    if rev_est is None or (isinstance(rev_est, float) and np.isnan(rev_est)):
        rev_est = estimates.get("rev_next_q")
        rev_comp_idx = -3
    if rev_est is not None and pd.notna(rev_est) and "revenue" in data.columns:
        rev_vals = data["revenue"].dropna()
        if len(rev_vals) >= abs(rev_comp_idx):
            comparable = rev_vals.iloc[rev_comp_idx]
            if comparable != 0 and pd.notna(comparable):
                implied_yoy = (rev_est / comparable - 1) * 100
                result["rev_implied_yoy"] = implied_yoy
                recent_yoy = compute_yoy_growth(data["revenue"]).dropna()
                if len(recent_yoy) >= 1:
                    last_actual = recent_yoy.iloc[-1]
                    if implied_yoy > last_actual + 5:
                        result["rev_guidance_signal"] = "ACCELERATING"
                    elif implied_yoy < last_actual - 5:
                        result["rev_guidance_signal"] = "DECELERATING"
                    else:
                        result["rev_guidance_signal"] = "STABLE"

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Section D — Composite Scoring
# ═══════════════════════════════════════════════════════════════════════════════

def compute_composite_score(r2, cv, decelerating, zscore, acf_lag4,
                            mean_growth=0.0, raw_r2=0.0,
                            op_leverage_collapse=False, margin_declining=False):
    """Combine all signals into a 0–100 Genuine Growth score.

    Key insight: R² measures whether growth rates trend linearly. But a
    steady-state grower (consistent 20% YoY) has R²≈0 — that's actually
    great. So we combine R² with CV: low CV + any R² = genuine growth.

    We also consider raw_r2 — the R² of the absolute series itself.
    A company whose revenue is on a clean upward trajectory will have
    high raw_r2 even when YoY growth rates are volatile due to base
    effects (e.g. NVDA recovery from crypto bust → AI boom).
    """
    # ── Consistency: best of growth-rate R², (1-CV), or raw-series R² ──
    r2_val = r2 if pd.notna(r2) else 0.0
    cv_val = min(cv, 2.0) if pd.notna(cv) else 1.0
    cv_s = max(0, 1 - cv_val)  # low CV → high score
    raw_r2_val = raw_r2 if pd.notna(raw_r2) else 0.0
    consistency_s = max(r2_val, cv_s, raw_r2_val)

    # ── Growth positivity: is average growth solidly positive? ──
    mg = mean_growth if pd.notna(mean_growth) else 0.0
    growth_s = np.clip(mg / 30.0, 0, 1)  # 30%+ mean growth → full score

    # ── Deceleration ──
    decel_s = 0.0 if decelerating else 1.0 if decelerating is not None else 0.5

    # ── Peak z-score ──
    z_s = max(0, 1 - abs(zscore) / 3.0) if pd.notna(zscore) else 0.5

    # ── Cyclicality (ACF lag-4) ──
    acf_s = np.clip((acf_lag4 + 1) / 2, 0, 1) if pd.notna(acf_lag4) else 0.5

    # Penalty factors for leverage/margin issues
    leverage_penalty = 0.85 if op_leverage_collapse else 1.0
    margin_penalty = 0.90 if margin_declining else 1.0

    raw = (0.30 * consistency_s + 0.20 * growth_s + 0.20 * decel_s +
           0.15 * z_s + 0.15 * acf_s)
    score = raw * 100 * leverage_penalty * margin_penalty

    return {
        "score": score, "grade": _grade(score), "label": _label(score),
        "components": {
            "consistency": consistency_s,
            "growth_positivity": growth_s,
            "deceleration": decel_s,
            "peak_zscore": z_s,
            "cyclicality": acf_s,
        },
    }


def _grade(score):
    if score >= 70:
        return "A"
    elif score >= 55:
        return "B"
    elif score >= 40:
        return "C"
    elif score >= 25:
        return "D"
    return "F"


def _label(score):
    if score >= 70:
        return "Genuine Growth Compounder"
    elif score >= 55:
        return "Probable Genuine Growth"
    elif score >= 40:
        return "Mixed / Sector-Dependent"
    elif score >= 25:
        return "Likely Cyclical"
    return "Cyclical Peak Risk"


# ═══════════════════════════════════════════════════════════════════════════════
# Section E — Analysis Coordinator
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_ticker(data, estimates):
    """Run all analysis across EPS and Revenue and return results dict."""
    results = {}

    for metric in ["eps", "revenue"]:
        s = data[metric].dropna()
        yoy = compute_yoy_growth(s)
        trend = compute_trend_r2(yoy)
        cv = compute_cv(yoy)
        peak = compute_peak_zscore(s)
        decel = compute_deceleration(yoy)
        acf = compute_autocorrelation(yoy)
        qoq = compute_qoq_growth(s)
        # R² of the raw absolute series — captures clean upward trajectories
        # even when YoY growth rates are volatile due to base effects
        raw_r2 = np.nan
        if len(s) >= 4:
            x = np.arange(len(s))
            _, _, r, _, _ = stats.linregress(x, s.values)
            raw_r2 = r ** 2
        results[metric] = {"yoy": yoy, "qoq": qoq, "raw": s, "raw_r2": raw_r2,
                           **trend, **cv, **peak, **decel, **acf}

    # Operating leverage & margins
    leverage = check_operating_leverage(data)
    margins = check_margin_compression(data)
    guidance = check_guidance_signal(data, estimates)

    results["leverage"] = leverage
    results["margins"] = margins
    results["key_factors"] = compute_key_factors(data)
    results["guidance"] = guidance

    # Store raw estimate values for absolute chart panels
    # Use None/NaN-only check (not Python `or`) to avoid treating 0.0 as missing,
    # matching the logic in check_guidance_signal() so both charts use the same quarter.
    if estimates:
        eps_abs = estimates.get("eps_current_q")
        if eps_abs is None or (isinstance(eps_abs, float) and np.isnan(eps_abs)):
            eps_abs = estimates.get("eps_next_q")
        guidance["eps_est_abs"] = eps_abs

        rev_abs = estimates.get("rev_current_q")
        if rev_abs is None or (isinstance(rev_abs, float) and np.isnan(rev_abs)):
            rev_abs = estimates.get("rev_next_q")
        guidance["rev_est_abs"] = rev_abs
    else:
        guidance["eps_est_abs"] = None
        guidance["rev_est_abs"] = None

    # Compute implied margins from analyst revenue estimate + recent cost ratios
    guidance["gm_est"] = None
    guidance["om_est"] = None
    rev_est_val = guidance["rev_est_abs"]
    if rev_est_val is not None and pd.notna(rev_est_val) and rev_est_val > 0:
        # Implied GM: use average COGS ratio from last 2 quarters
        if "gross_profit" in data.columns and "revenue" in data.columns:
            rev_recent = data["revenue"].dropna().iloc[-2:]
            gp_recent = data["gross_profit"].dropna().iloc[-2:]
            if len(rev_recent) >= 2 and len(gp_recent) >= 2:
                avg_gm_ratio = (gp_recent.values / rev_recent.values).mean()
                guidance["gm_est"] = avg_gm_ratio * 100  # as percentage

        # Implied OM: use average opex ratio from last 2 quarters
        if "op_income" in data.columns and "revenue" in data.columns:
            rev_recent = data["revenue"].dropna().iloc[-2:]
            oi_recent = data["op_income"].dropna().iloc[-2:]
            if len(rev_recent) >= 2 and len(oi_recent) >= 2:
                avg_om_ratio = (oi_recent.values / rev_recent.values).mean()
                guidance["om_est"] = avg_om_ratio * 100  # as percentage

    # P/S ratio (current and forward)
    mcap = estimates.get("market_cap") if estimates else None
    if mcap and "revenue" in data.columns:
        rev_vals = data["revenue"].dropna()
        if len(rev_vals) >= 4:
            ttm_rev = rev_vals.iloc[-4:].sum()
            if ttm_rev > 0:
                guidance["ps_current"] = mcap / ttm_rev
            # Forward P/S: replace oldest TTM quarter with estimated next-Q rev
            rev_est = estimates.get("rev_next_q") or estimates.get("rev_current_q")
            if rev_est is not None and pd.notna(rev_est) and ttm_rev > 0:
                fwd_ttm = rev_vals.iloc[-3:].sum() + rev_est
                if fwd_ttm > 0:
                    guidance["ps_forward"] = mcap / fwd_ttm

    # Composite score per metric, then average
    any_collapse = (leverage.get("ebitda_collapse") or
                    leverage.get("opinc_collapse") or False)
    any_margin_decline = (margins.get("gross_margin_declining") or
                          margins.get("op_margin_declining") or False)

    scores = []
    for metric in ["eps", "revenue"]:
        m = results[metric]
        s = compute_composite_score(
            r2=m.get("r2", 0.5),
            cv=m.get("cv", 1.0),
            decelerating=m.get("decelerating"),
            zscore=m.get("zscore", 0.0),
            acf_lag4=m.get("acf_lag4", 0.0),
            mean_growth=m.get("mean_growth", 0.0),
            raw_r2=m.get("raw_r2", 0.0),
            op_leverage_collapse=any_collapse,
            margin_declining=any_margin_decline,
        )
        results[metric]["score_detail"] = s
        scores.append(s["score"])

    overall = np.nanmean(scores)

    # Average the component scores across EPS and Revenue for radar chart
    comp_keys = ["consistency", "growth_positivity", "deceleration", "peak_zscore", "cyclicality"]
    avg_components = {}
    for k in comp_keys:
        vals = [results[m]["score_detail"]["components"][k] for m in ["eps", "revenue"]]
        avg_components[k] = np.nanmean(vals)

    results["composite"] = {
        "score": overall,
        "grade": _grade(overall),
        "label": _label(overall),
        "components": avg_components,
    }

    # Rolling & institutional metrics
    results["rolling"] = compute_rolling_metrics(data)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Section F — Plotting
# ═══════════════════════════════════════════════════════════════════════════════

# Presentation constants
_TITLE_SIZE    = 18
_PANEL_TITLE   = 12
_TICK_SIZE     = 9
_LABEL_SIZE    = 8
_BADGE_SIZE    = 13
_ANNOT_SIZE    = 8

ACCENT_PURPLE  = "#A371F7"
ACCENT_CYAN    = "#56D4DD"


def _fmt_quarter(d):
    """Format a datetime to 'Q1'24' style."""
    q = (d.month - 1) // 3 + 1
    return f"Q{q}'{str(d.year)[2:]}"


def _style_ax(ax, q_labels=None, x_pos=None):
    """Apply consistent dark-theme styling to an axis."""
    ax.set_facecolor(BG)
    ax.tick_params(axis="y", colors=TEXT_DIM, labelsize=_TICK_SIZE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(BORDER)
    if q_labels is not None and x_pos is not None:
        ax.set_xticks(x_pos)
        if len(q_labels) > 16:
            ax.set_xticklabels([l if i % 2 == 0 else "" for i, l in enumerate(q_labels)],
                               rotation=45, ha="right", fontsize=_LABEL_SIZE, color=TEXT_DIM)
        else:
            ax.set_xticklabels(q_labels, rotation=45, ha="right",
                               fontsize=_LABEL_SIZE, color=TEXT_DIM)


def _add_watermark(fig, ticker):
    """Add data-source attribution watermark at bottom."""
    fig.text(0.50, 0.008,
             f"Generated {dt.date.today()}   |   Data: SEC EDGAR + yfinance   |   {ticker}",
             fontsize=7, color=TEXT_DIM, ha="center", va="bottom",
             fontstyle="italic", alpha=0.7)


def _add_score_badge(fig, score, grade, label_text, x=0.96, y=0.96, fontsize=None):
    """Draw score badge on figure."""
    fontsize = fontsize or _BADGE_SIZE
    score_color = ACCENT_GREEN if score >= 70 else ACCENT_ORANGE if score >= 40 else ACCENT_RED
    fig.text(x, y,
             f"  {score:.0f}/100  [{grade}]  {label_text}  ",
             fontsize=fontsize, fontweight="bold", color=BG,
             backgroundcolor=score_color, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor=score_color,
                       edgecolor=score_color))


def _add_suptitle(fig, title, subtitle_parts=None, last_earnings=None):
    """Draw main title and optional subtitle line."""
    title_str = title
    if last_earnings is not None:
        le_str = _fmt_quarter(last_earnings)
        title_str += f"    (Last Earnings Included: {le_str})"
    fig.suptitle(title_str, fontsize=_TITLE_SIZE, fontweight="bold",
                 color=TEXT_BRIGHT, x=0.07, ha="left", y=0.96)
    if subtitle_parts:
        fig.text(0.07, 0.935, "  |  ".join(subtitle_parts),
                 fontsize=9, color=TEXT_DIM, ha="left", va="top")


def _fmt_value(val, is_revenue=True):
    """Format a financial value with appropriate unit."""
    if is_revenue:
        abs_val = abs(val)
        if abs_val >= 1e9:
            return f"${val / 1e9:.1f}B"
        elif abs_val >= 1e6:
            return f"${val / 1e6:.0f}M"
        else:
            return f"${val:,.0f}"
    else:
        return f"${val:.2f}"


def _plot_metric_panel(ax, dates, yoy, metrics, label, color,
                       guidance_yoy=None):
    """Render one panel of the growth chart.
    guidance_yoy: if provided, draw a shaded projected bar at next position."""
    ax.set_facecolor(BG)

    # Quarter labels
    q_labels = [_fmt_quarter(d) for d in dates]

    # Bar chart of YoY growth
    valid_idx = ~yoy.isna()
    x_pos = np.arange(len(dates))
    bar_vals = yoy.values.copy()
    bar_vals[~valid_idx.values] = 0

    bar_colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in bar_vals]
    # Make the first 4 bars invisible (no YoY available)
    bar_alphas = [0.0 if i < 4 or not valid_idx.iloc[i] else 0.7 for i in range(len(bar_vals))]
    # Last bar full opacity
    if len(bar_alphas) > 0 and valid_idx.iloc[-1]:
        bar_alphas[-1] = 1.0

    for i, (xp, val, col, alpha) in enumerate(zip(x_pos, bar_vals, bar_colors, bar_alphas)):
        if alpha > 0:
            ax.bar(xp, val, color=col, alpha=alpha, width=0.7, edgecolor=BG,
                   linewidth=0.5, zorder=3)

    # Zero line
    ax.axhline(0, color=BORDER, linewidth=0.8, zorder=2)

    # Trend line (OLS on growth rates)
    valid_yoy = yoy.dropna()
    if len(valid_yoy) >= 4:
        x_valid = np.array([np.where(dates == d)[0][0] for d in valid_yoy.index
                            if d in dates.values])
        if len(x_valid) >= 4:
            slope, intercept, *_ = stats.linregress(np.arange(len(x_valid)),
                                                     valid_yoy.values[:len(x_valid)])
            trend_y = intercept + slope * np.arange(len(x_valid))
            ax.plot(x_valid, trend_y, color=color, linestyle="--", linewidth=1.5,
                    alpha=0.9, zorder=4, label=f"Trend ({slope:+.1f} pp/qtr)")

    # 8-quarter rolling mean
    if len(valid_yoy) >= 8:
        rolling = yoy.rolling(8, min_periods=4).mean()
        roll_valid = rolling.dropna()
        x_roll = np.array([np.where(dates == d)[0][0] for d in roll_valid.index
                           if d in dates.values])
        if len(x_roll) > 0:
            ax.plot(x_roll, roll_valid.values[:len(x_roll)], color=TEXT_DIM,
                    linestyle=":", linewidth=1.2, alpha=0.8, zorder=4,
                    label="8Q rolling avg")

    # Shaded IQR band
    if len(valid_yoy) >= 8:
        p25 = np.nanpercentile(valid_yoy.values, 25)
        p75 = np.nanpercentile(valid_yoy.values, 75)
        ax.axhspan(p25, p75, color=color, alpha=0.06, zorder=1)

    # Z-score annotation on most recent bar
    zscore = metrics.get("zscore", np.nan)
    if pd.notna(zscore) and valid_idx.iloc[-1]:
        z_color = ACCENT_GREEN if abs(zscore) < 1 else ACCENT_ORANGE if abs(zscore) < 2 else ACCENT_RED
        y_val = bar_vals[-1]
        offset = 3 if y_val >= 0 else -3
        ax.text(x_pos[-1], y_val + offset, f"z={zscore:.1f}",
                ha="center", va="bottom" if y_val >= 0 else "top",
                fontsize=_ANNOT_SIZE, color=z_color, fontweight="bold", zorder=5)

    # Deceleration arrow
    if metrics.get("decelerating"):
        ax.annotate("", xy=(x_pos[-1] + 0.5, bar_vals[-1] if valid_idx.iloc[-1] else 0),
                     xytext=(x_pos[-1] + 0.5, (bar_vals[-1] if valid_idx.iloc[-1] else 0) + 10),
                     arrowprops=dict(arrowstyle="->", color=ACCENT_ORANGE, lw=2),
                     zorder=5)
        ax.text(x_pos[-1] + 0.7, bar_vals[-1] if valid_idx.iloc[-1] else 0,
                "decel", fontsize=_ANNOT_SIZE, color=ACCENT_ORANGE, va="center", zorder=5)

    # Guidance projected bar (shaded, at next x position)
    _guidance_set_ticks = False
    if guidance_yoy is not None and pd.notna(guidance_yoy):
        g_x = x_pos[-1] + 1
        g_color = ACCENT_GREEN if guidance_yoy >= 0 else ACCENT_RED
        ax.bar(g_x, guidance_yoy, color=g_color, alpha=0.25, width=0.7,
               edgecolor=g_color, linewidth=1.0, linestyle="--",
               hatch="//", zorder=3)
        ax.text(g_x, guidance_yoy + (2 if guidance_yoy >= 0 else -2),
                f"Est\n{guidance_yoy:+.1f}%", ha="center",
                va="bottom" if guidance_yoy >= 0 else "top",
                fontsize=_ANNOT_SIZE, color=g_color, fontstyle="italic", zorder=5)
        # Add the estimate label to x-axis
        q_labels.append("Est")
        all_ticks = np.append(x_pos, g_x)
        ax.set_xticks(all_ticks)
        if len(q_labels) > 16:
            ax.set_xticklabels([l if i % 2 == 0 or i == len(q_labels) - 1 else ""
                                for i, l in enumerate(q_labels)],
                               rotation=45, ha="right", fontsize=_LABEL_SIZE, color=TEXT_DIM)
        else:
            ax.set_xticklabels(q_labels, rotation=45, ha="right",
                               fontsize=_LABEL_SIZE, color=TEXT_DIM)
        _guidance_set_ticks = True

    # Panel title
    r2 = metrics.get("r2", np.nan)
    cv = metrics.get("cv", np.nan)
    slope = metrics.get("slope_pct_per_qtr", np.nan)
    title_parts = [f"{label} Growth YoY%"]
    if pd.notna(r2):
        title_parts.append(f"R\u00b2={r2:.2f}")
    if pd.notna(cv):
        title_parts.append(f"CV={cv:.2f}")
    if pd.notna(slope):
        title_parts.append(f"Trend: {slope:+.1f} pp/qtr")
    ax.set_title("   ".join(title_parts), fontsize=_PANEL_TITLE, fontweight="bold",
                 color=TEXT_BRIGHT, loc="left", pad=10)

    # Axis styling (skip if guidance already set ticks)
    if not _guidance_set_ticks:
        ax.set_xticks(x_pos)
        if len(q_labels) > 16:
            ax.set_xticklabels([l if i % 2 == 0 else "" for i, l in enumerate(q_labels)],
                               rotation=45, ha="right", fontsize=_LABEL_SIZE, color=TEXT_DIM)
        else:
            ax.set_xticklabels(q_labels, rotation=45, ha="right",
                               fontsize=_LABEL_SIZE, color=TEXT_DIM)
    ax.tick_params(axis="y", colors=TEXT_DIM, labelsize=_TICK_SIZE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(BORDER)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                  edgecolor=BORDER, labelcolor=TEXT_MID)


# ─── Chart 1: Core Fundamentals ──────────────────────────────────────────────

def _plot_chart1_core_fundamentals(ticker, data, results, ticker_dir):
    """Create the 3-panel core fundamentals chart for presentations."""
    fig = plt.figure(figsize=(16, 13))
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.45,
                           left=0.07, right=0.96, top=0.88, bottom=0.05,
                           height_ratios=[1, 1, 0.8])

    dates = data.index.to_series()

    # ── Panels 1-2: EPS & Revenue YoY ──
    colors = [ACCENT_BLUE, ACCENT_GREEN]
    labels = ["EPS", "Revenue"]
    guidance = results.get("guidance", {})
    guidance_yoys = [guidance.get("eps_implied_yoy"), guidance.get("rev_implied_yoy")]

    axes = []
    for i, (metric, label, color, g_yoy) in enumerate(zip(
            ["eps", "revenue"], labels, colors, guidance_yoys)):
        ax = fig.add_subplot(gs[i])
        _plot_metric_panel(ax, dates, results[metric]["yoy"],
                           results[metric], label, color,
                           guidance_yoy=g_yoy)
        axes.append(ax)

    # P/S annotation on Revenue panel
    ps_cur = guidance.get("ps_current")
    ps_fwd = guidance.get("ps_forward")
    if ps_cur is not None or ps_fwd is not None:
        ps_parts = []
        if ps_cur is not None:
            ps_parts.append(f"P/S (TTM): {ps_cur:.1f}x")
        if ps_fwd is not None:
            ps_parts.append(f"P/S (Fwd): {ps_fwd:.1f}x")
        ps_text = "   ".join(ps_parts)
        axes[1].text(0.99, 0.97, ps_text, transform=axes[1].transAxes,
                     ha="right", va="top", fontsize=9, color=TEXT_MID,
                     fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT,
                               edgecolor=BORDER, alpha=0.9),
                     zorder=6)

    # ── Panel 3: Margin trends ──
    ax_m = fig.add_subplot(gs[2])
    ax_m.set_facecolor(BG)
    margins = results["margins"]
    has_margin = False

    if margins["gross_margin"] is not None:
        gm = margins["gross_margin"]
        ax_m.plot(np.arange(len(gm)), gm.values, color=ACCENT_GOLD,
                  linewidth=2.0, marker="o", markersize=4, label="Gross Margin %",
                  zorder=3)
        if len(gm) >= 4:
            x = np.arange(len(gm))
            sl, intc, *_ = stats.linregress(x, gm.values)
            ax_m.plot(x, intc + sl * x, color=ACCENT_GOLD, linestyle="--",
                      linewidth=1, alpha=0.6, zorder=2)
        has_margin = True

    if margins["op_margin"] is not None:
        om = margins["op_margin"]
        ax_m.plot(np.arange(len(om)), om.values, color=ACCENT_BLUE,
                  linewidth=2.0, marker="s", markersize=4, label="Operating Margin %",
                  zorder=3)
        if len(om) >= 4:
            x = np.arange(len(om))
            sl, intc, *_ = stats.linregress(x, om.values)
            ax_m.plot(x, intc + sl * x, color=ACCENT_BLUE, linestyle="--",
                      linewidth=1, alpha=0.6, zorder=2)
        has_margin = True

    # Margin estimates: use analyst-implied margins if available, else trend slope
    guidance = results.get("guidance", {})
    if has_margin:
        n_pts = len(data.index)

        if margins["gross_margin"] is not None:
            gm = margins["gross_margin"]
            gm_est_val = guidance.get("gm_est")
            if gm_est_val is None or pd.isna(gm_est_val):
                # Fallback to slope extrapolation
                if pd.notna(margins.get("gross_margin_slope")):
                    gm_est_val = gm.iloc[-1] + margins["gross_margin_slope"]
            if gm_est_val is not None and pd.notna(gm_est_val):
                ax_m.scatter([n_pts], [gm_est_val], color=ACCENT_GOLD, marker="D", s=50,
                             alpha=0.4, zorder=4, edgecolors=ACCENT_GOLD, linewidths=1.5)
                ax_m.plot([len(gm) - 1, n_pts], [gm.iloc[-1], gm_est_val],
                          color=ACCENT_GOLD, linestyle=":", linewidth=1.2, alpha=0.4, zorder=3)
                ax_m.text(n_pts + 0.15, gm_est_val, f"{gm_est_val:.1f}%",
                          fontsize=_ANNOT_SIZE, color=ACCENT_GOLD, fontstyle="italic",
                          va="center", zorder=5)

        if margins["op_margin"] is not None:
            om = margins["op_margin"]
            om_est_val = guidance.get("om_est")
            if om_est_val is None or pd.isna(om_est_val):
                # Fallback to slope extrapolation
                if pd.notna(margins.get("op_margin_slope")):
                    om_est_val = om.iloc[-1] + margins["op_margin_slope"]
            if om_est_val is not None and pd.notna(om_est_val):
                ax_m.scatter([n_pts], [om_est_val], color=ACCENT_BLUE, marker="D", s=50,
                             alpha=0.4, zorder=4, edgecolors=ACCENT_BLUE, linewidths=1.5)
                ax_m.plot([len(om) - 1, n_pts], [om.iloc[-1], om_est_val],
                          color=ACCENT_BLUE, linestyle=":", linewidth=1.2, alpha=0.4, zorder=3)
                ax_m.text(n_pts + 0.15, om_est_val, f"{om_est_val:.1f}%",
                          fontsize=_ANNOT_SIZE, color=ACCENT_BLUE, fontstyle="italic",
                          va="center", zorder=5)

    if has_margin:
        q_labels = [_fmt_quarter(d) for d in data.index]
        if margins["gross_margin"] is not None or margins["op_margin"] is not None:
            q_labels.append("Est")
        all_ticks = np.arange(len(q_labels))
        ax_m.set_xticks(all_ticks)
        if len(q_labels) > 16:
            ax_m.set_xticklabels([l if i % 2 == 0 or i == len(q_labels) - 1 else ""
                                  for i, l in enumerate(q_labels)],
                                 rotation=45, ha="right", fontsize=_LABEL_SIZE, color=TEXT_DIM)
        else:
            ax_m.set_xticklabels(q_labels, rotation=45, ha="right",
                                 fontsize=_LABEL_SIZE, color=TEXT_DIM)

        gm_slope = margins.get("gross_margin_slope", np.nan)
        om_slope = margins.get("op_margin_slope", np.nan)
        title_parts = ["Margin Trends"]
        if pd.notna(gm_slope):
            title_parts.append(f"GM slope={gm_slope:+.2f}pp/qtr")
        if pd.notna(om_slope):
            title_parts.append(f"OM slope={om_slope:+.2f}pp/qtr")
        ax_m.set_title("   ".join(title_parts), fontsize=_PANEL_TITLE, fontweight="bold",
                       color=TEXT_BRIGHT, loc="left", pad=10)
    else:
        ax_m.text(0.5, 0.5, "Margin data unavailable", transform=ax_m.transAxes,
                  ha="center", va="center", fontsize=11, color=TEXT_DIM)

    ax_m.tick_params(axis="y", colors=TEXT_DIM, labelsize=_TICK_SIZE)
    ax_m.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax_m.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_m.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax_m.spines[spine].set_color(BORDER)
    if has_margin:
        ax_m.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                    edgecolor=BORDER, labelcolor=TEXT_MID)

    # ── Title, badge, subtitle ──
    comp = results["composite"]
    _add_suptitle(fig, f"Fundamental Growth Analysis: {ticker}",
                  subtitle_parts=_build_subtitle_parts(results),
                  last_earnings=data.index[-1])
    _add_score_badge(fig, comp["score"], comp["grade"], comp["label"])
    _add_watermark(fig, ticker)

    # Save
    out_path = os.path.join(ticker_dir, f"fundamentals_{ticker}_{dt.date.today()}.png")
    fig.savefig(out_path, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart 1 saved: {out_path}")
    return out_path


def _build_subtitle_parts(results):
    """Build the subtitle warning/guidance parts."""
    parts = []
    guidance = results.get("guidance", {})
    eps_sig = guidance.get("eps_guidance_signal")
    rev_sig = guidance.get("rev_guidance_signal")
    if eps_sig:
        parts.append(f"EPS Guidance: {eps_sig}")
    if rev_sig:
        parts.append(f"Rev Guidance: {rev_sig}")
    leverage = results.get("leverage", {})
    if leverage.get("ebitda_collapse"):
        parts.append("\u26a0 EBITDA Leverage Collapse")
    if leverage.get("opinc_collapse"):
        parts.append("\u26a0 OpInc Leverage Collapse")
    margins_r = results.get("margins", {})
    if margins_r.get("gross_margin_declining"):
        parts.append("\u26a0 Gross Margin Compression")
    if margins_r.get("op_margin_declining"):
        parts.append("\u26a0 Operating Margin Compression")
    return parts


# ─── Chart 2: Growth Analysis Deep Dive ──────────────────────────────────────

def _plot_chart2_deep_dive(ticker, data, results, ticker_dir):
    """Create the 4-panel deep dive analysis chart for presentations."""
    fig = plt.figure(figsize=(16, 16))
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30,
                           left=0.08, right=0.95, top=0.88, bottom=0.05)

    dates = data.index.to_series()
    q_labels = [_fmt_quarter(d) for d in dates]
    x_pos = np.arange(len(dates))

    # ════════════════════════════════════════════════════════════════════════
    # Shared setup for Panels 1 & 2
    # ════════════════════════════════════════════════════════════════════════
    rev_vals = data["revenue"].values if "revenue" in data.columns else None
    eps_vals = data["eps"].values if "eps" in data.columns else None

    guidance = results.get("guidance", {})
    rev_est_abs = guidance.get("rev_est_abs")
    eps_est_abs = guidance.get("eps_est_abs")

    _ROLL_WIN = 8

    # ════════════════════════════════════════════════════════════════════════
    # Panel 1 (top-left): Quarterly EPS + Estimate + 8Q Rolling Avg
    # ════════════════════════════════════════════════════════════════════════
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BG)

    if eps_vals is not None:
        has_eps_est = eps_est_abs is not None and pd.notna(eps_est_abs)
        est_x = x_pos[-1] + 1 if has_eps_est else None
        all_x_eps = np.append(x_pos, est_x) if has_eps_est else x_pos
        all_labels_eps = q_labels + (["Est"] if has_eps_est else [])

        # Quarterly bars
        ax1.bar(x_pos, eps_vals, width=0.7, color=ACCENT_BLUE,
                alpha=0.55, label="EPS", zorder=3, edgecolor=BG, linewidth=0.5)

        # Estimate bar
        if has_eps_est:
            ax1.bar(est_x, eps_est_abs, width=0.7,
                    color=ACCENT_BLUE, alpha=0.25, zorder=3,
                    edgecolor=ACCENT_BLUE, linewidth=1.0, linestyle="--",
                    hatch="//", label="Est")

        # 8Q rolling average
        eps_series = pd.Series(eps_vals, index=dates)
        eps_roll = eps_series.rolling(_ROLL_WIN, min_periods=4).mean()
        valid_eps_roll = eps_roll.dropna()
        if len(valid_eps_roll) >= 2:
            x_er = np.array([np.where(dates == d)[0][0] for d in valid_eps_roll.index])
            ax1.plot(x_er, valid_eps_roll.values, color=ACCENT_ORANGE, linewidth=2.5,
                     marker="o", markersize=4, zorder=5,
                     label=f"{_ROLL_WIN}Q Avg")

        ax1.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
        ax1.set_title("Quarterly EPS", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax1, all_labels_eps, all_x_eps)
        ax1.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                   edgecolor=BORDER, labelcolor=TEXT_MID)
    else:
        ax1.text(0.5, 0.5, "EPS data unavailable",
                 transform=ax1.transAxes, ha="center", va="center",
                 fontsize=11, color=TEXT_DIM)
        ax1.set_title("Quarterly EPS", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax1)

    # ════════════════════════════════════════════════════════════════════════
    # Panel 2 (top-right): Quarterly Revenue + Estimate + 8Q Rolling Avg
    # ════════════════════════════════════════════════════════════════════════
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BG)

    if rev_vals is not None:
        has_rev_est = rev_est_abs is not None and pd.notna(rev_est_abs)
        est_x_r = x_pos[-1] + 1 if has_rev_est else None
        all_x_rev = np.append(x_pos, est_x_r) if has_rev_est else x_pos
        all_labels_rev = q_labels + (["Est"] if has_rev_est else [])

        # Quarterly bars
        ax2.bar(x_pos, rev_vals, width=0.7, color=ACCENT_GREEN,
                alpha=0.55, label="Revenue", zorder=3, edgecolor=BG, linewidth=0.5)

        # Estimate bar
        if has_rev_est:
            ax2.bar(est_x_r, rev_est_abs, width=0.7,
                    color=ACCENT_GREEN, alpha=0.25, zorder=3,
                    edgecolor=ACCENT_GREEN, linewidth=1.0, linestyle="--",
                    hatch="//", label="Est")

        # 8Q rolling average
        rev_series = pd.Series(rev_vals, index=dates)
        rev_roll = rev_series.rolling(_ROLL_WIN, min_periods=4).mean()
        valid_rev_roll = rev_roll.dropna()
        if len(valid_rev_roll) >= 2:
            x_rr = np.array([np.where(dates == d)[0][0] for d in valid_rev_roll.index])
            ax2.plot(x_rr, valid_rev_roll.values, color=ACCENT_ORANGE, linewidth=2.5,
                     marker="o", markersize=4, zorder=5,
                     label=f"{_ROLL_WIN}Q Avg")

        # Format revenue axis
        max_rev = np.nanmax(np.abs(rev_vals))
        if max_rev >= 1e9:
            ax2.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"${v / 1e9:.1f}B"))
        elif max_rev >= 1e6:
            ax2.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"${v / 1e6:.0f}M"))
        ax2.set_title("Quarterly Revenue", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax2, all_labels_rev, all_x_rev)
        ax2.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                   edgecolor=BORDER, labelcolor=TEXT_MID)
    else:
        ax2.text(0.5, 0.5, "Revenue data unavailable",
                 transform=ax2.transAxes, ha="center", va="center",
                 fontsize=11, color=TEXT_DIM)
        ax2.set_title("Quarterly Revenue", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax2)

    # ════════════════════════════════════════════════════════════════════════
    # Panel 3 (bottom-left): Key Factors Checklist
    # ════════════════════════════════════════════════════════════════════════
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(BG)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")

    ax3.set_title("Key Factors", fontsize=_PANEL_TITLE,
                  fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)

    kf = results.get("key_factors", {})
    margins_data = results.get("margins", {})
    leverage = results.get("leverage", {})

    # Font sizes for Key Factors / Sell Signals panels
    _KF_ICON = 14
    _KF_LABEL = 12
    _KF_VALUE = 11
    _KF_DESC = 9

    def _check_icon(condition, val_str=""):
        """Return (icon, color, value_string) for a checklist item."""
        if condition is None:
            return "\u2014", TEXT_DIM, val_str or "N/A"  # em dash
        elif condition:
            return "\u2713", ACCENT_GREEN, val_str  # checkmark
        else:
            return "\u2717", ACCENT_RED, val_str  # X mark

    y = 0.93
    row_h = 0.115

    # --- Factor 1: Gross Margin improving 1-2% annually ---
    gm_change = kf.get("gm_annual_change")
    gm_improving = kf.get("gm_improving")
    if gm_change is not None and pd.notna(gm_change):
        val_s = f"{gm_change:+.1f}pp/yr"
    elif kf.get("gm_recent") is not None:
        val_s = f"{kf['gm_recent']:.1f}% (trend N/A)"
    else:
        val_s = "N/A"
    icon, color, val_s = _check_icon(gm_improving, val_s)
    ax3.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y, "GM Improving 1-2% Annually", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax3.transAxes)
    ax3.text(0.62, y, val_s, fontsize=_KF_VALUE, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    y -= row_h

    # --- Factor 2: FCF Conversion Rate trending toward 100% ---
    fcf_conv = kf.get("fcf_conversion")
    fcf_good = kf.get("fcf_conversion_good")
    if fcf_conv is not None:
        val_s = f"{fcf_conv:.0f}%"
        trend = kf.get("fcf_conversion_trending_up")
        if trend is not None:
            val_s += " \u2191" if trend else " \u2193"
    else:
        val_s = "N/A"
    icon, color, val_s = _check_icon(fcf_good, val_s)
    ax3.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y, "FCF Conversion Rate", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax3.transAxes)
    ax3.text(0.62, y, val_s, fontsize=_KF_VALUE, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y - 0.03, "CFO / Net Income \u2265 80% = healthy cash generation",
             fontsize=_KF_DESC, color=TEXT_DIM, va="top", transform=ax3.transAxes, fontstyle="italic")
    y -= row_h

    # --- Factor 3: Operating Leverage Factor > 1.5 ---
    op_lev = kf.get("op_leverage_factor")
    op_lev_good = kf.get("op_leverage_good")
    if op_lev is not None:
        val_s = f"{op_lev:.2f}x"
    else:
        val_s = "N/A"
    icon, color, val_s = _check_icon(op_lev_good, val_s)
    ax3.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y, "Operating Leverage > 1.5x", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax3.transAxes)
    ax3.text(0.62, y, val_s, fontsize=_KF_VALUE, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y - 0.03, "EBITDA growth / Revenue growth = business scalability",
             fontsize=_KF_DESC, color=TEXT_DIM, va="top", transform=ax3.transAxes, fontstyle="italic")
    y -= row_h

    # --- Factor 4: ROIC Trend rebounding ---
    roic = kf.get("roic")
    roic_prev = kf.get("roic_prev")
    roic_rebound = kf.get("roic_rebounding")
    if roic is not None:
        val_s = f"{roic:.1f}%"
        if roic_prev is not None:
            val_s += f" (was {roic_prev:.1f}%)"
    else:
        val_s = "N/A"
    icon, color, val_s = _check_icon(roic_rebound, val_s)
    ax3.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y, "ROIC Rebounding", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax3.transAxes)
    ax3.text(0.62, y, val_s, fontsize=_KF_VALUE, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    y -= row_h

    # --- Factor 5: Working Capital Efficiency ---
    dso = kf.get("dso_current")
    dso_down = kf.get("dso_trending_down")
    wc_turn = kf.get("wc_turnover_current")
    wc_rebound = kf.get("wc_turnover_rebounding")

    # DSO
    if dso is not None:
        val_s = f"DSO: {dso:.0f}d"
        if dso_down is not None:
            val_s += " \u2193" if dso_down else " \u2191"
    else:
        val_s = "DSO: N/A"
    icon, color, val_s = _check_icon(dso_down, val_s)
    ax3.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)
    ax3.text(0.06, y, "Working Capital Efficiency", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax3.transAxes)
    ax3.text(0.62, y, val_s, fontsize=_KF_VALUE, color=color, fontweight="bold",
             va="top", transform=ax3.transAxes)

    # WC Turnover on second sub-line
    if wc_turn is not None:
        wc_s = f"WC Turn: {wc_turn:.1f}x"
        if wc_rebound is not None:
            wc_s += " \u2191" if wc_rebound else " \u2193"
        wc_color = ACCENT_GREEN if wc_rebound else (ACCENT_RED if wc_rebound is False else TEXT_DIM)
    else:
        wc_s = "WC Turn: N/A"
        wc_color = TEXT_DIM
    ax3.text(0.62, y - 0.03, wc_s, fontsize=_KF_DESC, color=wc_color,
             fontweight="bold", va="top", transform=ax3.transAxes)

    # ════════════════════════════════════════════════════════════════════════
    # Panel 4 (bottom-right): Sell Signals
    # ════════════════════════════════════════════════════════════════════════
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(BG)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis("off")

    ax4.set_title("Sell Signals", fontsize=_PANEL_TITLE,
                  fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)

    y = 0.90
    sell_row_h = 0.18

    # --- Sell Signal 1: Revenue Deceleration ---
    rev_decel = kf.get("rev_decel_2q")
    rev_below = kf.get("rev_below_25")
    rev_latest = kf.get("rev_growth_latest")
    sell_rev = rev_decel or rev_below
    if rev_latest is not None:
        val_s = f"Latest: {rev_latest:+.1f}% YoY"
        if rev_decel:
            val_s += " | Decelerating 2Q+"
        if rev_below and not rev_decel:
            val_s += " | Below 25%"
    else:
        val_s = "N/A"
        sell_rev = None
    # Invert: sell signal triggered = bad (red)
    if sell_rev is True:
        icon, color = "\u26a0", ACCENT_RED
    elif sell_rev is False:
        icon, color = "\u2713", ACCENT_GREEN
    else:
        icon, color = "\u2014", TEXT_DIM
    ax4.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax4.transAxes)
    ax4.text(0.06, y, "Rev Growth Decel 2Q+ or < 25%", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax4.transAxes)
    ax4.text(0.06, y - 0.04, val_s, fontsize=_KF_VALUE, color=color,
             va="top", transform=ax4.transAxes)
    y -= sell_row_h

    # --- Sell Signal 2: Operating Leverage Collapse ---
    ebitda_collapse = leverage.get("ebitda_collapse")
    ebitda_qtrs = leverage.get("ebitda_collapse_qtrs", 0)
    opinc_collapse = leverage.get("opinc_collapse")
    sell_lev = ebitda_collapse or opinc_collapse
    if ebitda_collapse is not None:
        val_s = f"EBITDA lag: {ebitda_qtrs}Q"
        if opinc_collapse:
            val_s += f" | OpInc lag: {leverage.get('opinc_collapse_qtrs', 0)}Q"
    else:
        val_s = "No EBITDA data"
        sell_lev = None
    if sell_lev is True:
        icon, color = "\u26a0", ACCENT_RED
    elif sell_lev is False:
        icon, color = "\u2713", ACCENT_GREEN
    else:
        icon, color = "\u2014", TEXT_DIM
    ax4.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax4.transAxes)
    ax4.text(0.06, y, "Operating Leverage Collapse", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax4.transAxes)
    ax4.text(0.06, y - 0.04, val_s, fontsize=_KF_VALUE, color=color,
             va="top", transform=ax4.transAxes)
    ax4.text(0.06, y - 0.07, "EBITDA growing slower than revenue for 2+ quarters",
             fontsize=_KF_DESC, color=TEXT_DIM, va="top", transform=ax4.transAxes, fontstyle="italic")
    y -= sell_row_h

    # --- Sell Signal 3: Margin Compression ---
    gm_declining = margins_data.get("gross_margin_declining")
    om_declining = margins_data.get("op_margin_declining")
    sell_margin = gm_declining or om_declining
    parts = []
    gm_slope = margins_data.get("gross_margin_slope")
    om_slope = margins_data.get("op_margin_slope")
    if gm_slope is not None and pd.notna(gm_slope):
        parts.append(f"GM slope: {gm_slope:+.2f}pp/qtr{'  \u26a0' if gm_declining else ''}")
    if om_slope is not None and pd.notna(om_slope):
        parts.append(f"OM slope: {om_slope:+.2f}pp/qtr{'  \u26a0' if om_declining else ''}")
    val_s = " | ".join(parts) if parts else "N/A"
    if sell_margin is True:
        icon, color = "\u26a0", ACCENT_RED
    elif sell_margin is False:
        icon, color = "\u2713", ACCENT_GREEN
    else:
        icon, color = "\u2014", TEXT_DIM
    ax4.text(0.02, y, icon, fontsize=_KF_ICON, color=color, fontweight="bold",
             va="top", transform=ax4.transAxes)
    ax4.text(0.06, y, "Margin Compression", fontsize=_KF_LABEL,
             color=TEXT_BRIGHT, fontweight="bold", va="top", transform=ax4.transAxes)
    ax4.text(0.06, y - 0.04, val_s, fontsize=_KF_VALUE, color=color,
             va="top", transform=ax4.transAxes)
    y -= sell_row_h

    # --- Overall Signal Count ---
    sell_count = sum(1 for s in [sell_rev, sell_lev, sell_margin] if s is True)
    kf_pass = sum(1 for s in [gm_improving, fcf_good, op_lev_good, roic_rebound, dso_down]
                  if s is True)
    kf_total = sum(1 for s in [gm_improving, fcf_good, op_lev_good, roic_rebound, dso_down]
                   if s is not None)

    y -= 0.02
    ax4.plot([0.02, 0.98], [y + 0.04, y + 0.04],
             color=BORDER, linewidth=0.8, transform=ax4.transAxes)

    if sell_count >= 2:
        verdict = "CAUTION: Multiple sell signals active"
        v_color = ACCENT_RED
    elif sell_count == 1:
        verdict = "WATCH: One sell signal active"
        v_color = ACCENT_ORANGE
    else:
        verdict = "CLEAR: No sell signals"
        v_color = ACCENT_GREEN

    ax4.text(0.02, y, "VERDICT:", fontsize=_KF_LABEL, color=TEXT_DIM,
             fontweight="bold", va="top", transform=ax4.transAxes)
    ax4.text(0.18, y, verdict, fontsize=_KF_LABEL, color=v_color,
             fontweight="bold", va="top", transform=ax4.transAxes)
    ax4.text(0.02, y - 0.05, f"Key Factors: {kf_pass}/{kf_total} passing | "
             f"Sell Signals: {sell_count}/3 triggered",
             fontsize=_KF_VALUE, color=TEXT_MID, va="top", transform=ax4.transAxes)

    # ── Figure title, badge, watermark ──
    comp = results["composite"]
    _add_suptitle(fig, f"Growth Analysis Deep Dive: {ticker}",
                  subtitle_parts=_build_subtitle_parts(results),
                  last_earnings=data.index[-1])
    _add_score_badge(fig, comp["score"], comp["grade"], comp["label"], fontsize=10)
    _add_watermark(fig, ticker)

    # Save
    out_path = os.path.join(ticker_dir, f"analysis_{ticker}_{dt.date.today()}.png")
    fig.savefig(out_path, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart 2 saved: {out_path}")
    return out_path


# ─── Ticker Summary Text File ─────────────────────────────────────────────────

def _load_learnings_db():
    """Load the learnings database if it exists alongside this script."""
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "learnings_db.json")
    if not os.path.exists(db_path):
        return None
    import json
    with open(db_path, "r") as f:
        return json.load(f)


def _classify_archetype(results):
    """Classify ticker into an archetype based on current results."""
    margins = results.get("margins", {})
    comp = results["composite"]
    components = comp.get("components", {})

    om_slope = margins.get("op_margin_slope", 0) or 0
    om_series = margins.get("op_margin")
    om_level = float(om_series.iloc[-1]) if om_series is not None and len(om_series) > 0 else 0
    gm_slope = margins.get("gross_margin_slope", 0) or 0
    gm_series = margins.get("gross_margin")
    gm_level = float(gm_series.iloc[-1]) if gm_series is not None and len(gm_series) > 0 else None

    growth_pos = components.get("growth_positivity", 0)
    score = comp["score"]

    # Check exclusion archetypes first
    if om_level < -100 and om_slope > 50:
        return "pre_revenue_hypergrowth", "EXCLUDE from framework (R9). Use TAM/narrative analysis."
    if om_series is not None and len(om_series) >= 4:
        om_range = float(om_series.max() - om_series.min())
        rev = results.get("revenue", {})
        rev_cv = rev.get("cv", 0)
        if om_range > 100 and (rev_cv or 0) > 0.90:
            return "crypto_commodity_proxy", "EXCLUDE from framework (R12)"

    # Value trap
    if growth_pos >= 0.8 and om_slope < 0 and om_level < -30:
        return "value_trap_cash_burner", "AVOID (R1)"

    # Quality deceleration vs margin expansion for profitable companies
    if om_level > 40 and om_slope > 0:
        decel = components.get("deceleration", 1)
        if om_slope > 1.5:
            # Strong OM slope = still in margin expansion phase, not just quality decel
            return "margin_expansion", "R10 - OM slope still strongly accelerating. HOLD/ADD."
        if decel < 0.3 or (score < 50):
            return "quality_deceleration", "R4 potential - score cliff + rising OM"
        return "quality_deceleration", "Quality compounder - HOLD"

    # Margin expansion
    if -30 < om_level < 15 and om_slope > 0.3:
        return "margin_expansion", "R2/R10 - watch OM inflection"

    # Pre-profit ambiguous
    if om_level < -30 and om_slope > 0:
        return "pre_profit_ambiguous", "WATCH (R8) - wait for GM confirmation"

    # Turnaround
    rev = results.get("revenue", {})
    rev_yoy = rev.get("yoy")
    if rev_yoy is not None and len(rev_yoy) >= 4:
        recent_pos = (rev_yoy.iloc[-2:] > 0).all() if len(rev_yoy) >= 2 else False
        prior_neg = (rev_yoy.iloc[-6:-2] < 0).any() if len(rev_yoy) >= 6 else False
        if recent_pos and prior_neg and om_slope > 0:
            return "turnaround_inflection", "R5 - revenue inflection + positive OM"

    # Fallback
    if om_slope < 0:
        return "value_trap_cash_burner", "CAUTION - negative OM slope"
    return "mixed", "Mixed signals - classify manually"


def _identify_rules(results, archetype):
    """Identify which quantitative rules are triggered."""
    rules = []
    margins = results.get("margins", {})
    comp = results["composite"]
    components = comp.get("components", {})

    om_slope = margins.get("op_margin_slope", 0) or 0
    om_series = margins.get("op_margin")
    om_level = float(om_series.iloc[-1]) if om_series is not None and len(om_series) > 0 else 0
    gm_series = margins.get("gross_margin")
    gm_level = float(gm_series.iloc[-1]) if gm_series is not None and len(gm_series) > 0 else None
    growth_pos = components.get("growth_positivity", 0)
    score = comp["score"]

    # R1: Value Trap
    if growth_pos >= 0.8 and om_slope < 0 and om_level < -30:
        rules.append(("R1", "AVOID", "Value Trap: Growth + negative OM slope + deep losses"))

    # R2: Margin Inflection
    if -5 < om_level < 15 and om_slope > 1.0 and om_series is not None and len(om_series) >= 4:
        if float(om_series.iloc[-4]) < 0 <= float(om_series.iloc[-1]):
            rules.append(("R2", "BUY", f"Margin Inflection: OM crossed positive at {om_level:.1f}%"))

    # R3: OM Slope Peak Trim
    if archetype == "quality_deceleration" and 0 < om_slope < 0.2:
        rules.append(("R3", "TRIM", f"OM slope faded to +{om_slope:.2f}pp - near peak"))

    # R4: Quality Decel Contrarian
    if om_level > 40 and om_slope > 0 and score < 50:
        rules.append(("R4", "BUY", f"Quality decel: OM {om_level:.0f}% + slope +{om_slope:.2f}pp but score {score:.0f}"))

    # R9: Pre-revenue exclusion
    if om_level < -100 and om_slope > 50:
        rules.append(("R9", "EXCLUDE", "Pre-revenue: OM < -100%, slope meaningless at depth"))

    # R10: OM Slope Acceleration
    if om_slope > 1.0 and om_level > -10:
        rules.append(("R10", "HOLD/ADD", f"OM slope +{om_slope:.2f}pp with OM at {om_level:.1f}% - expansion runway"))

    # R12: Commodity proxy
    if om_series is not None and len(om_series) >= 4:
        om_range = float(om_series.max() - om_series.min())
        if om_range > 100:
            rules.append(("R12", "EXCLUDE", f"Commodity proxy: OM range {om_range:.0f}pp"))

    # R13: Dual signal
    if any(r[0] == "R2" for r in rules) and any(r[0] == "R4" for r in rules):
        rules.append(("R13", "STRONG BUY", "Dual convergence: R2 (margin inflection) + R4 (quality decel)"))

    return rules


def _write_ticker_summary(ticker, data, results, out_path):
    """Write a brief text summary based on the learnings framework."""
    margins = results.get("margins", {})
    comp = results["composite"]
    components = comp.get("components", {})
    leverage = results.get("leverage", {})

    score = comp["score"]
    grade = comp["grade"]
    label_text = comp["label"]

    om_slope = margins.get("op_margin_slope", np.nan)
    om_series = margins.get("op_margin")
    om_level = float(om_series.iloc[-1]) if om_series is not None and len(om_series) > 0 else np.nan
    gm_slope = margins.get("gross_margin_slope", np.nan)
    gm_series = margins.get("gross_margin")
    gm_level = float(gm_series.iloc[-1]) if gm_series is not None and len(gm_series) > 0 else np.nan

    rev = results.get("revenue", {})
    eps = results.get("eps", {})

    # Classify
    archetype, signal = _classify_archetype(results)
    rules = _identify_rules(results, archetype)

    last_q = _fmt_quarter(data.index[-1])
    n_q = len(data)

    lines = []
    lines.append("=" * 72)
    lines.append(f"  TICKER SUMMARY: {ticker}  |  {last_q}  |  {n_q} quarters")
    lines.append(f"  Generated: {dt.date.today()}  |  Score: {score:.0f}/100 [{grade}] {label_text}")
    lines.append("=" * 72)
    lines.append("")

    # Key Metrics
    lines.append("  KEY METRICS")
    lines.append("  " + "-" * 40)
    if pd.notna(om_slope):
        om_dir = "ACCELERATING" if om_slope > 0.5 else "POSITIVE" if om_slope > 0 else "FLAT" if om_slope > -0.1 else "NEGATIVE"
        lines.append(f"  OM Slope:     {om_slope:+.2f} pp/qtr  ({om_dir})")
    if pd.notna(om_level):
        lines.append(f"  OM Level:     {om_level:.1f}%")
    if pd.notna(gm_level):
        lines.append(f"  GM Level:     {gm_level:.1f}%  (slope: {gm_slope:+.2f} pp/qtr)" if pd.notna(gm_slope) else f"  GM Level:     {gm_level:.1f}%")

    rev_r2 = rev.get("r2", np.nan)
    rev_cv = rev.get("cv", np.nan)
    rev_mean = rev.get("mean_growth", np.nan)
    if pd.notna(rev_mean):
        lines.append(f"  Rev Growth:   {rev_mean:+.1f}% avg YoY  (R2={rev_r2:.2f}, CV={rev_cv:.2f})" if pd.notna(rev_r2) else f"  Rev Growth:   {rev_mean:+.1f}% avg YoY")

    eps_mean = eps.get("mean_growth", np.nan)
    if pd.notna(eps_mean):
        lines.append(f"  EPS Growth:   {eps_mean:+.1f}% avg YoY")

    lines.append("")

    # Composite Score Breakdown
    lines.append("  COMPOSITE SCORE BREAKDOWN")
    lines.append("  " + "-" * 40)
    for factor, weight in [("consistency", "30%"), ("growth_positivity", "20%"),
                           ("deceleration", "20%"), ("peak_zscore", "15%"),
                           ("cyclicality", "15%")]:
        val = components.get(factor, np.nan)
        name = factor.replace("_", " ").title()
        if pd.notna(val):
            bar = "#" * int(val * 10) + "." * (10 - int(val * 10))
            lines.append(f"  {name:<22} {val:.2f}  [{bar}]  ({weight})")
    lines.append("")

    # Archetype Classification
    archetype_names = {
        "turnaround_inflection": "Turnaround Inflection (AAOI pattern)",
        "margin_expansion": "Margin Expansion (CVNA/RELY/PLTR pattern)",
        "value_trap_cash_burner": "Value Trap / Cash Burner (FCEL pattern)",
        "quality_deceleration": "Quality Deceleration (NVDA/CRWD/MSFT pattern)",
        "pre_revenue_hypergrowth": "Pre-Revenue Hypergrowth (IONQ pattern)",
        "crypto_commodity_proxy": "Crypto / Commodity Proxy (HUT pattern)",
        "pre_profit_ambiguous": "Pre-Profit Ambiguous (RDW/RKLB pattern)",
        "mixed": "Mixed / Unclassified",
    }
    lines.append("  ARCHETYPE CLASSIFICATION")
    lines.append("  " + "-" * 40)
    lines.append(f"  Type:   {archetype_names.get(archetype, archetype)}")
    lines.append(f"  Signal: {signal}")
    lines.append("")

    # Rules Triggered
    if rules:
        lines.append("  RULES TRIGGERED")
        lines.append("  " + "-" * 40)
        for rule_id, action, desc in rules:
            lines.append(f"  {rule_id:<4} {action:<12} {desc}")
        lines.append("")

    # Flags & Warnings
    flags = []
    if leverage.get("ebitda_collapse"):
        flags.append("EBITDA Leverage Collapse")
    if leverage.get("opinc_collapse"):
        flags.append("OpIncome Leverage Collapse")
    if margins.get("gross_margin_declining"):
        flags.append(f"Gross Margin Declining ({gm_slope:+.2f} pp/qtr)" if pd.notna(gm_slope) else "Gross Margin Declining")
    if margins.get("op_margin_declining"):
        flags.append(f"Op Margin Declining ({om_slope:+.2f} pp/qtr)" if pd.notna(om_slope) else "Op Margin Declining")

    eps_decel = results["eps"].get("decelerating")
    rev_decel = results["revenue"].get("decelerating")
    if eps_decel:
        flags.append("EPS Decelerating")
    if rev_decel:
        flags.append("Revenue Decelerating")

    if flags:
        lines.append("  FLAGS & WARNINGS")
        lines.append("  " + "-" * 40)
        for f in flags:
            lines.append(f"  ! {f}")
        lines.append("")

    # Key Factors Checklist
    kf = results.get("key_factors", {})
    lines.append("  KEY FACTORS CHECKLIST")
    lines.append("  " + "-" * 40)

    gm_change = kf.get("gm_annual_change")
    gm_improving = kf.get("gm_improving")
    if gm_change is not None and pd.notna(gm_change):
        status = "PASS" if gm_improving else "FAIL"
        lines.append(f"  [{status}] GM Improving 1-2%/yr:      {gm_change:+.1f}pp/yr")
    else:
        lines.append(f"  [N/A]  GM Improving 1-2%/yr:      insufficient data")

    fcf_conv = kf.get("fcf_conversion")
    fcf_good = kf.get("fcf_conversion_good")
    if fcf_conv is not None:
        status = "PASS" if fcf_good else "FAIL"
        trend_s = ""
        if kf.get("fcf_conversion_trending_up") is not None:
            trend_s = " (trending up)" if kf["fcf_conversion_trending_up"] else " (trending down)"
        lines.append(f"  [{status}] FCF Conversion >= 80%:     {fcf_conv:.0f}%{trend_s}")
    else:
        lines.append(f"  [N/A]  FCF Conversion >= 80%:     no CFO/NI data")

    op_lev = kf.get("op_leverage_factor")
    op_lev_good = kf.get("op_leverage_good")
    if op_lev is not None:
        status = "PASS" if op_lev_good else "FAIL"
        lines.append(f"  [{status}] Op Leverage Factor > 1.5x: {op_lev:.2f}x")
    else:
        lines.append(f"  [N/A]  Op Leverage Factor > 1.5x: no EBITDA data")

    roic = kf.get("roic")
    roic_rebound = kf.get("roic_rebounding")
    if roic is not None:
        status = "PASS" if roic_rebound else "FAIL"
        prev_s = f" (was {kf['roic_prev']:.1f}%)" if kf.get("roic_prev") is not None else ""
        lines.append(f"  [{status}] ROIC Rebounding:           {roic:.1f}%{prev_s}")
    else:
        lines.append(f"  [N/A]  ROIC Rebounding:           no equity/debt data")

    dso = kf.get("dso_current")
    dso_down = kf.get("dso_trending_down")
    if dso is not None:
        status = "PASS" if dso_down else "FAIL"
        lines.append(f"  [{status}] DSO Trending Down:         {dso:.0f} days")
    else:
        lines.append(f"  [N/A]  DSO Trending Down:         no AR data")

    wc_turn = kf.get("wc_turnover_current")
    wc_rebound = kf.get("wc_turnover_rebounding")
    if wc_turn is not None:
        status = "PASS" if wc_rebound else "FAIL"
        lines.append(f"  [{status}] WC Turnover Rebounding:    {wc_turn:.1f}x")
    else:
        lines.append(f"  [N/A]  WC Turnover Rebounding:    no CA/CL data")
    lines.append("")

    # Sell Signals
    lines.append("  SELL SIGNALS")
    lines.append("  " + "-" * 40)
    rev_decel_2q = kf.get("rev_decel_2q")
    rev_below_25 = kf.get("rev_below_25")
    rev_latest = kf.get("rev_growth_latest")
    sell_rev = rev_decel_2q or rev_below_25
    if rev_latest is not None:
        status = "TRIGGERED" if sell_rev else "CLEAR"
        lines.append(f"  [{status}] Rev Decel 2Q+ or <25%:  Latest {rev_latest:+.1f}% YoY")
    else:
        lines.append(f"  [N/A]     Rev Decel 2Q+ or <25%")

    ebitda_collapse = leverage.get("ebitda_collapse")
    if ebitda_collapse is not None:
        status = "TRIGGERED" if ebitda_collapse else "CLEAR"
        lines.append(f"  [{status}] Leverage Collapse:       EBITDA lag {leverage.get('ebitda_collapse_qtrs', 0)}Q")
    else:
        lines.append(f"  [N/A]     Leverage Collapse")

    gm_decl = margins.get("gross_margin_declining")
    om_decl = margins.get("op_margin_declining")
    sell_margin = gm_decl or om_decl
    if sell_margin is not None:
        status = "TRIGGERED" if sell_margin else "CLEAR"
        lines.append(f"  [{status}] Margin Compression:      GM slope {gm_slope:+.2f}, OM slope {om_slope:+.2f}" if pd.notna(gm_slope) and pd.notna(om_slope) else f"  [{status}] Margin Compression")
    else:
        lines.append(f"  [N/A]     Margin Compression")

    sell_count = sum(1 for s in [sell_rev, ebitda_collapse, sell_margin] if s is True)
    kf_pass = sum(1 for s in [gm_improving, fcf_good, op_lev_good, roic_rebound, dso_down]
                  if s is True)
    kf_total = sum(1 for s in [gm_improving, fcf_good, op_lev_good, roic_rebound, dso_down]
                   if s is not None)
    lines.append(f"  >> Key Factors: {kf_pass}/{kf_total} passing | Sell Signals: {sell_count}/3 triggered")
    lines.append("")

    # Rolling / Institutional Metrics
    rolling = results.get("rolling", {})
    if rolling:
        lines.append("  ROLLING & INSTITUTIONAL METRICS (8Q)")
        lines.append("  " + "-" * 40)
        for metric, label in [("eps", "EPS"), ("revenue", "Revenue")]:
            rm = rolling.get(metric)
            if rm is None:
                continue
            ryoy = rm.get("rolling_yoy_latest", np.nan)
            rslope = rm.get("roll_slope_pct", np.nan)
            rcv = rm.get("rolling_cv_latest", np.nan)
            bs = rm.get("beat_streak_current", 0)
            brate = rm.get("beat_rate", np.nan)
            rr2 = rm.get("rolling_r2_latest", np.nan)
            rskew = rm.get("rolling_skewness", np.nan)
            mae4 = rm.get("forecast_mae_4q", np.nan)
            mae8 = rm.get("forecast_mae_8q", np.nan)
            tb_sig = rm.get("trend_break_significant", False)

            parts = []
            if pd.notna(ryoy):
                parts.append(f"RollYoY={ryoy:+.1f}%")
            if pd.notna(rslope):
                parts.append(f"Slope={rslope:+.2f}%/q")
            if pd.notna(rcv):
                parts.append(f"CV={rcv:.3f}")
            if pd.notna(brate):
                parts.append(f"Beat={bs}({brate:.0f}%)")
            if pd.notna(rr2):
                parts.append(f"R²={rr2:.3f}")
            if pd.notna(rskew):
                rskew_8q = rm.get("rolling_skew_latest", np.nan)
                skew_s = f"Skew={rskew:+.2f}"
                if pd.notna(rskew_8q):
                    skew_s += f"/{rskew_8q:+.2f}"
                parts.append(skew_s)
            if tb_sig:
                parts.append(f"BREAK={rm.get('trend_break_date', '?')}")
            lines.append(f"  {label:>7}:  {' | '.join(parts)}")

            # Seasonal + Forecast on second line
            si = rm.get("seasonal_index")
            parts2 = []
            if si:
                sw = rm.get("seasonal_weakest")
                ss = rm.get("seasonal_strongest")
                if sw and ss:
                    parts2.append(f"Season: {sw[0]}={sw[1]:.2f}→{ss[0]}={ss[1]:.2f}")
            if pd.notna(mae4) or pd.notna(mae8):
                m4s = f"{mae4:.1f}%" if pd.notna(mae4) else "n/a"
                m8s = f"{mae8:.1f}%" if pd.notna(mae8) else "n/a"
                opt = rm.get("optimal_window", "?")
                parts2.append(f"MAE: 4Q={m4s}, 8Q={m8s} (best:{opt})")
            if parts2:
                lines.append(f"           {' | '.join(parts2)}")

        gq = rolling.get("growth_quality")
        if gq and gq.get("label") != "N/A":
            src = gq.get("source", "rolling_yoy")
            src_label = "roll YoY" if src == "rolling_yoy" else "slope%"
            eps_m = gq.get("eps_metric", np.nan)
            rev_m = gq.get("rev_metric", np.nan)
            eps_s = f"{eps_m:+.1f}%" if pd.notna(eps_m) else "n/a"
            rev_s = f"{rev_m:+.1f}%" if pd.notna(rev_m) else "n/a"
            lines.append(f"  Quality:  {gq['label']}  "
                         f"(EPS {eps_s} / Rev {rev_s}, {src_label}, ratio={gq['ratio']:.2f}x)")
        lines.append("")

    # Watchpoints
    lines.append("  WATCHPOINTS FOR NEXT EARNINGS")
    lines.append("  " + "-" * 40)
    if archetype == "margin_expansion":
        lines.append("  - Does OM slope continue to accelerate or has it peaked? (R3 vs R10)")
        lines.append("  - Has OM crossed/stayed positive?")
    elif archetype == "quality_deceleration":
        lines.append("  - Does revenue deceleration stabilize?")
        lines.append("  - Does OM slope stay positive? If yes + score dip = R4 buy.")
    elif archetype == "turnaround_inflection":
        lines.append("  - Does revenue stay positive YoY?")
        lines.append("  - Does OM slope stay positive? (R5 vs R6)")
    elif archetype == "pre_profit_ambiguous":
        lines.append("  - Does GM hold above 20% for 2+ consecutive quarters?")
        lines.append("  - Does OM slope re-accelerate above +2.0 pp/qtr?")
    elif archetype == "value_trap_cash_burner":
        lines.append("  - Does OM slope finally turn positive?")
        lines.append("  - If not, continue to AVOID regardless of revenue growth.")
    elif archetype in ("pre_revenue_hypergrowth", "crypto_commodity_proxy"):
        lines.append("  - Framework does not apply. Use alternative analysis.")
    else:
        lines.append("  - Monitor OM slope direction and acceleration.")
        lines.append("  - Watch for archetype clarification as more data arrives.")
    lines.append("")
    lines.append("=" * 72)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


# ─── Chart 3: Price vs Reported EPS Fair Value (FastGraphs style) ─────────────

# Chart 3 uses a lighter background palette for better readability
_C3_BG       = "#1C2128"
_C3_PANEL    = "#2D333B"
_C3_GRID     = "#373E47"
_C3_BORDER   = "#444C56"
_C3_TEXT     = "#ADBAC7"
_C3_TEXT_BR  = "#F0F6FC"


def _plot_chart3_price_vs_fair_value(ticker, data, results, ticker_dir):
    """Create FastGraphs-style price vs reported-EPS fair value chart.

    Uses reported diluted EPS (already per-share from SEC EDGAR), avoiding
    the shares-outstanding problem entirely.
    """
    from scipy.interpolate import PchipInterpolator

    # ── Need reported EPS ──
    if "eps" not in data.columns or data["eps"].dropna().empty:
        print(f"  [{ticker}] No reported EPS data for chart 3, skipping.")
        return None

    eps = data["eps"].dropna().sort_index()

    # ── Compute TTM EPS at each quarter end ──
    ttm_eps = {}
    for i in range(3, len(eps)):
        qtr_date = eps.index[i]
        ttm_eps[qtr_date] = eps.iloc[i - 3:i + 1].sum()

    if len(ttm_eps) < 2:
        print(f"  [{ticker}] Not enough TTM EPS data for chart 3, skipping.")
        return None

    ttm_series = pd.Series(ttm_eps).sort_index()

    # ── Fetch daily price history ──
    try:
        start_date = (data.index[0] - pd.DateOffset(months=3)).strftime("%Y-%m-%d")
        tk = yf.Ticker(ticker)
        price_df = tk.history(start=start_date, auto_adjust=True)
        if price_df.empty:
            print(f"  [{ticker}] No price history for chart 3, skipping.")
            return None
    except Exception as e:
        print(f"  [{ticker}] Price fetch failed for chart 3: {e}")
        return None

    prices = price_df["Close"]
    if prices.index.tz is not None:
        prices = prices.copy()
        prices.index = prices.index.tz_localize(None)

    # ── Trim price data to start at first TTM date ──
    prices = prices[prices.index >= ttm_series.index[0]]
    price_dates = prices.index

    # ── Compute Normal P/E (median of historical price / TTM EPS) ──
    # Filter: skip quarters where TTM EPS is below 25% of the peak (trough distortion)
    peak_eps = ttm_series.max()
    eps_floor = peak_eps * 0.25 if peak_eps > 0 else 0

    pe_samples = []
    for qtr_date, ttm_val in ttm_series.items():
        if ttm_val <= eps_floor:
            continue
        diffs = np.abs((price_dates - qtr_date).total_seconds())
        if len(diffs) == 0:
            continue
        p = float(prices.iloc[diffs.argmin()])
        pe = p / ttm_val
        if 0 < pe < 100:
            pe_samples.append(pe)

    normal_pe = float(np.median(pe_samples)) if pe_samples else 15.0

    # ── Smooth interpolation of TTM EPS to daily ──
    _epoch = pd.Timestamp("1970-01-01")
    ttm_days = (ttm_series.index - _epoch).days.astype(float)
    ttm_vals = ttm_series.values.astype(float)
    daily_days = (price_dates - _epoch).days.astype(float)

    if len(ttm_series) >= 3:
        pchip = PchipInterpolator(ttm_days, ttm_vals, extrapolate=False)
        daily_eps = pchip(daily_days)
        daily_eps = pd.Series(daily_eps).ffill().bfill().values
    else:
        daily_eps = np.interp(daily_days, ttm_days, ttm_vals)

    # ── Growth rate — trailing 2-year CAGR of TTM EPS ──
    # Using a shorter window avoids distortion from V-shaped recoveries
    # where early trough or peak values skew the full-history CAGR.
    positive_eps = ttm_series[ttm_series > 0]
    growth_rate = 0.0
    if len(positive_eps) >= 2:
        cutoff = positive_eps.index[-1] - pd.DateOffset(years=2)
        recent = positive_eps[positive_eps.index >= cutoff]
        if len(recent) >= 2:
            first, last = float(recent.iloc[0]), float(recent.iloc[-1])
            n_years = max((recent.index[-1] - recent.index[0]).days / 365.25, 0.5)
            growth_rate = (last / first) ** (1.0 / n_years) - 1.0
        else:
            # Fall back to full history if <2 years of positive data
            first, last = float(positive_eps.iloc[0]), float(positive_eps.iloc[-1])
            n_years = max((positive_eps.index[-1] - positive_eps.index[0]).days / 365.25, 1.0)
            growth_rate = (last / first) ** (1.0 / n_years) - 1.0

    # ── Valuation lines ──
    fair_value = daily_eps * normal_pe

    # Peter Lynch PEG=1 line: fair P/E = growth rate (%). Floor 15x, cap 60x.
    growth_pct = growth_rate * 100  # e.g. 0.25 → 25
    LYNCH_PE = min(max(growth_pct, 15.0), 60.0)
    lynch_value = daily_eps * LYNCH_PE

    # Conservative base: always 15x
    BASE_PE = 15.0
    base_value = daily_eps * BASE_PE

    current_price = float(prices.iloc[-1])
    current_fv = float(fair_value[-1]) if fair_value[-1] > 0 else current_price
    fv_ratio = current_price / current_fv if current_fv > 0 else 1.0
    current_eps = float(ttm_series.iloc[-1])

    # ═══════════════════════════════════════════════════════════════════════
    # Build the chart — lighter background, bigger header fonts
    # ═══════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(_C3_BG)
    ax.set_facecolor(_C3_PANEL)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.84, bottom=0.08)

    # ── Header: Ticker + Key Metrics ──
    fig.text(0.07, 0.97, f"{ticker}", fontsize=22, fontweight="bold",
             color=_C3_TEXT_BR, ha="left", va="top")
    fig.text(0.07, 0.91, "Price vs Earnings-Justified Value (Reported EPS)",
             fontsize=10, color=_C3_TEXT, ha="left", va="top")

    # Metric pills — larger fonts
    metric_items = [
        ("Growth Rate", f"{growth_rate:+.1%}",
         ACCENT_GREEN if growth_rate > 0 else ACCENT_RED),
        ("Fair Value Ratio", f"{fv_ratio:.2f}x",
         ACCENT_GREEN if fv_ratio <= 1.0 else ACCENT_ORANGE if fv_ratio <= 1.3 else ACCENT_RED),
        ("Normal P/E", f"{normal_pe:.1f}x", ACCENT_BLUE),
        ("PEG=1 P/E", f"{LYNCH_PE:.0f}x", "#E0B0FF"),
        ("TTM EPS", f"${current_eps:.2f}", ACCENT_BLUE),
        ("Price", f"${current_price:.2f}", _C3_TEXT_BR),
    ]
    for i, (label, value, color) in enumerate(metric_items):
        x = 0.35 + i * 0.115
        fig.text(x, 0.97, value, fontsize=16, fontweight="bold",
                 color=color, ha="center", va="top")
        fig.text(x, 0.925, label, fontsize=9, color=_C3_TEXT, ha="center", va="top")

    # ── Green filled area: EPS × 15x (base / conservative valuation) ──
    ax.fill_between(price_dates, 0, base_value, color=ACCENT_GREEN,
                    alpha=0.30, linewidth=0, zorder=2,
                    label=f"EPS × {BASE_PE:.0f}x P/E (base value)")

    # ── Purple dashed line: PEG=1 growth-implied value ──
    ax.plot(price_dates, lynch_value, color="#E0B0FF", linewidth=2.0,
            linestyle="--", alpha=0.85, zorder=3,
            label=f"EPS × {LYNCH_PE:.0f}x P/E (PEG=1 value)")

    # ── Orange line: EPS × Normal P/E (historical average valuation) ──
    ax.plot(price_dates, fair_value, color=ACCENT_ORANGE, linewidth=2.5,
            alpha=0.9, zorder=3,
            label=f"EPS × {normal_pe:.1f}x P/E (normal value)")

    # ── Projected EPS estimate point (one quarter forward) ──
    guidance = results.get("guidance", {})
    eps_est_abs = guidance.get("eps_est_abs")
    if eps_est_abs is not None and pd.notna(eps_est_abs) and len(eps) >= 4:
        # Forward TTM: drop oldest quarter from current TTM, add the estimate
        last_4 = eps.iloc[-4:]           # the 4 quarters making current TTM
        fwd_ttm = last_4.iloc[1:].sum() + eps_est_abs  # drop oldest, add est
        # Project date: ~1 quarter (90 days) after last price date
        proj_date = price_dates[-1] + pd.Timedelta(days=90)

        fwd_normal = fwd_ttm * normal_pe
        fwd_lynch  = fwd_ttm * LYNCH_PE
        fwd_base   = fwd_ttm * BASE_PE

        # Dashed projection lines from last actual to forward point
        last_date = price_dates[-1]
        ax.plot([last_date, proj_date], [float(fair_value[-1]), fwd_normal],
                color=ACCENT_ORANGE, linewidth=2.0, linestyle=":", alpha=0.7, zorder=3)
        ax.plot([last_date, proj_date], [float(lynch_value[-1]), fwd_lynch],
                color="#E0B0FF", linewidth=2.0, linestyle=":", alpha=0.7, zorder=3)
        ax.plot([last_date, proj_date], [float(base_value[-1]), fwd_base],
                color=ACCENT_GREEN, linewidth=2.0, linestyle=":", alpha=0.5, zorder=3)

        # Marker dots at the projected point
        ax.scatter([proj_date], [fwd_normal], color=ACCENT_ORANGE, s=50,
                   zorder=5, edgecolors="white", linewidths=0.8)
        ax.scatter([proj_date], [fwd_lynch], color="#E0B0FF", s=50,
                   zorder=5, edgecolors="white", linewidths=0.8)

        # Annotation labels
        ax.annotate(f"Est ${fwd_normal:.0f}", (proj_date, fwd_normal),
                    textcoords="offset points", xytext=(8, 0), fontsize=9,
                    color=ACCENT_ORANGE, fontweight="bold", va="center")
        ax.annotate(f"Est ${fwd_lynch:.0f}", (proj_date, fwd_lynch),
                    textcoords="offset points", xytext=(8, 0), fontsize=9,
                    color="#E0B0FF", fontweight="bold", va="center")

        # Add forward TTM EPS to header area
        fig.text(0.07, 0.875, f"Fwd TTM EPS (est): ${fwd_ttm:.2f}",
                 fontsize=9, color=_C3_TEXT, ha="left", va="top",
                 style="italic")

    # ── Price line (dark for contrast on lighter background) ──
    ax.plot(price_dates, prices.values, color="#1A1A2E", linewidth=1.4,
            alpha=0.9, label="Price", zorder=4)

    # ── Axis styling ──
    ax.set_ylabel("Price / Earnings-Justified Value ($)", fontsize=10,
                  color=_C3_TEXT)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=10, facecolor=_C3_PANEL,
              edgecolor=_C3_BORDER, labelcolor=_C3_TEXT_BR)
    ax.tick_params(axis="both", colors=_C3_TEXT, labelsize=10)
    ax.yaxis.grid(True, color=_C3_GRID, linewidth=0.5, zorder=0)
    ax.xaxis.grid(True, color=_C3_GRID, linewidth=0.3, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(_C3_BORDER)

    _add_watermark(fig, ticker)

    # Save
    out_path = os.path.join(ticker_dir,
                            f"price_vs_opearnings_{ticker}_{dt.date.today()}.png")
    fig.savefig(out_path, dpi=180, facecolor=BG, bbox_inches="tight")
    print(f"  Chart 3 saved: {out_path}")
    return out_path


# ─── Chart 4: Rolling & Institutional Metrics Dashboard ──────────────────────

def _plot_chart4_rolling_metrics(ticker, data, results, ticker_dir):
    """Create 6-panel dashboard of rolling institutional metrics."""
    rolling = results.get("rolling", {})
    if not rolling:
        print(f"  [{ticker}] No rolling metrics data for chart 4, skipping.")
        return None

    dates = data.index.to_series()
    q_labels = [_fmt_quarter(d) for d in dates]
    x_pos = np.arange(len(dates))

    fig = plt.figure(figsize=(16, 16))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.30,
                           left=0.08, right=0.95, top=0.88, bottom=0.05)

    # ── Header ──
    comp = results["composite"]
    _add_suptitle(fig, f"Rolling Metrics Dashboard: {ticker}",
                  last_earnings=data.index[-1])
    _add_score_badge(fig, comp["score"], comp["grade"], comp["label"])

    # Subtitle with Growth Quality + Skewness
    sub_parts = []
    gq = rolling.get("growth_quality")
    if gq and gq.get("label") != "N/A":
        sub_parts.append(f"Growth Quality: {gq['label']} ({gq['ratio']:.2f}x)")
    for metric, label in [("eps", "EPS"), ("revenue", "Rev")]:
        rm = rolling.get(metric)
        if rm:
            sk = rm.get("rolling_skewness", np.nan)
            if pd.notna(sk):
                sub_parts.append(f"{label} Skew={sk:+.2f}")
    if sub_parts:
        fig.text(0.08, 0.905, "  |  ".join(sub_parts),
                 fontsize=9, color=TEXT_DIM, ha="left", va="top")

    metric_configs = [
        ("eps", "EPS", ACCENT_BLUE, 0),
        ("revenue", "Revenue", ACCENT_GREEN, 1),
    ]

    for name, label, color, col in metric_configs:
        rm = rolling.get(name)
        if rm is None:
            # Empty panels
            for row in range(3):
                ax = fig.add_subplot(gs[row, col])
                ax.set_facecolor(BG)
                ax.text(0.5, 0.5, f"{label} data unavailable",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=11, color=TEXT_DIM)
                _style_ax(ax)
            continue

        raw_series = data[name].dropna() if name in data.columns else pd.Series(dtype=float)
        roll_avg = raw_series.rolling(_ROLL_WINDOW, min_periods=4).mean()

        # ══════════════════════════════════════════════════════════════════
        # Row 1: Rolling R² + Trend Break
        # ══════════════════════════════════════════════════════════════════
        ax1 = fig.add_subplot(gs[0, col])
        ax1.set_facecolor(BG)

        roll_r2 = rm.get("rolling_r2")
        if roll_r2 is not None:
            valid_r2 = roll_r2.dropna()
            if len(valid_r2) >= 2:
                x_r2 = np.array([np.where(dates == d)[0][0] for d in valid_r2.index
                                 if d in dates.values])
                vals_r2 = valid_r2.values[:len(x_r2)]

                # Filled area under curve
                ax1.fill_between(x_r2, 0, vals_r2, color=color, alpha=0.12, zorder=2)
                ax1.plot(x_r2, vals_r2, color=color, linewidth=2.0,
                         marker="o", markersize=3, zorder=4, label=f"R² ({label})")

                # Reference lines
                ax1.axhline(0.8, color=ACCENT_GREEN, linewidth=1.0, linestyle="--",
                            alpha=0.5, zorder=1)
                ax1.text(x_pos[0] - 0.3, 0.82, "High", fontsize=7, color=ACCENT_GREEN,
                         alpha=0.7, va="bottom")
                ax1.axhline(0.4, color=ACCENT_ORANGE, linewidth=1.0, linestyle="--",
                            alpha=0.5, zorder=1)
                ax1.text(x_pos[0] - 0.3, 0.42, "Low", fontsize=7, color=ACCENT_ORANGE,
                         alpha=0.7, va="bottom")

                # Annotate latest + mean
                r2_latest = rm.get("rolling_r2_latest", np.nan)
                r2_mean = rm.get("rolling_r2_mean", np.nan)
                if pd.notna(r2_latest):
                    ax1.annotate(f"R²={r2_latest:.3f}", (x_r2[-1], vals_r2[-1]),
                                 textcoords="offset points", xytext=(8, 0),
                                 fontsize=_ANNOT_SIZE, color=color,
                                 fontweight="bold", va="center")
                if pd.notna(r2_mean):
                    ax1.axhline(r2_mean, color=TEXT_DIM, linewidth=0.8,
                                linestyle=":", alpha=0.6, zorder=1)
                    ax1.text(x_pos[-1] + 0.5, r2_mean, f"avg={r2_mean:.3f}",
                             fontsize=7, color=TEXT_DIM, va="center")

        # Trend break marker
        if rm.get("trend_break_significant"):
            tb_date = rm.get("trend_break_date")
            tb_f = rm.get("trend_break_fstat", 0)
            s_pre = rm.get("trend_break_slope_pre", np.nan)
            s_post = rm.get("trend_break_slope_post", np.nan)
            # Find x position for break date
            try:
                tb_dt = pd.Timestamp(tb_date)
                diffs = np.abs((dates - tb_dt).dt.total_seconds())
                tb_x = int(diffs.argmin())
                ax1.axvline(tb_x, color=ACCENT_RED, linewidth=1.5, linestyle="--",
                            alpha=0.7, zorder=5)
                # Annotation
                if pd.notna(s_pre) and pd.notna(s_post):
                    ax1.text(tb_x + 0.3, 0.95, f"BREAK\nF={tb_f:.0f}\n{s_pre:+.1f}→{s_post:+.1f}%/q",
                             transform=ax1.get_xaxis_transform(),
                             fontsize=7, color=ACCENT_RED, fontweight="bold",
                             va="top", ha="left",
                             bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_LIGHT,
                                       edgecolor=ACCENT_RED, alpha=0.85))
            except Exception:
                pass

        ax1.set_ylim(-0.05, 1.05)
        ax1.set_title(f"Rolling R² (8Q) — {label}", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax1, q_labels, x_pos)
        ax1.legend(loc="lower left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                   edgecolor=BORDER, labelcolor=TEXT_MID)

        # ══════════════════════════════════════════════════════════════════
        # Row 2: Rolling CV + Beat/Miss Markers
        # ══════════════════════════════════════════════════════════════════
        ax2 = fig.add_subplot(gs[1, col])
        ax2.set_facecolor(BG)

        roll_cv = rm.get("rolling_cv")
        if roll_cv is not None:
            valid_cv = roll_cv.dropna()
            if len(valid_cv) >= 2:
                x_cv = np.array([np.where(dates == d)[0][0] for d in valid_cv.index
                                 if d in dates.values])
                vals_cv = valid_cv.values[:len(x_cv)]

                ax2.plot(x_cv, vals_cv, color=ACCENT_ORANGE, linewidth=2.0,
                         marker="D", markersize=3, zorder=4, label="Rolling CV")
                ax2.fill_between(x_cv, 0, vals_cv, color=ACCENT_ORANGE,
                                 alpha=0.08, zorder=2)

        # Beat/miss markers
        if len(raw_series) >= _ROLL_WINDOW and len(roll_avg.dropna()) > 0:
            beat_x, beat_y = [], []
            miss_x, miss_y = [], []
            for i in range(len(raw_series)):
                d = raw_series.index[i]
                if d not in dates.values:
                    continue
                xi = int(np.where(dates == d)[0][0])
                ra = roll_avg.iloc[i] if i < len(roll_avg) else np.nan
                if pd.notna(ra) and pd.notna(raw_series.iloc[i]):
                    if raw_series.iloc[i] > ra:
                        beat_x.append(xi)
                        beat_y.append(-0.05)  # below the CV line at bottom
                    else:
                        miss_x.append(xi)
                        miss_y.append(-0.05)

            if beat_x:
                ax2.scatter(beat_x, beat_y, color=ACCENT_GREEN, marker="^",
                            s=30, zorder=5, alpha=0.8, label="Beat")
            if miss_x:
                ax2.scatter(miss_x, miss_y, color=ACCENT_RED, marker="v",
                            s=30, zorder=5, alpha=0.8, label="Miss")

        # Annotations
        bs = rm.get("beat_streak_current", 0)
        brate = rm.get("beat_rate", np.nan)
        cv_trend = rm.get("rolling_cv_trend")
        annot_parts = []
        if pd.notna(brate):
            annot_parts.append(f"Streak: {bs}  |  Beat rate: {brate:.0f}%")
        if cv_trend:
            annot_parts.append(f"CV trend: {cv_trend}")
        rcv_latest = rm.get("rolling_cv_latest", np.nan)
        if pd.notna(rcv_latest):
            annot_parts.append(f"CV: {rcv_latest:.3f}")
        if annot_parts:
            ax2.text(0.99, 0.97, "\n".join(annot_parts),
                     transform=ax2.transAxes, fontsize=_ANNOT_SIZE,
                     color=TEXT_MID, ha="right", va="top",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT,
                               edgecolor=BORDER, alpha=0.85))

        ax2.set_title(f"Rolling CV & Beat Streak — {label}", fontsize=_PANEL_TITLE,
                      fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
        _style_ax(ax2, q_labels, x_pos)
        ax2.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                   edgecolor=BORDER, labelcolor=TEXT_MID)

    # ══════════════════════════════════════════════════════════════════════
    # Row 3, Left: Combined Seasonality (EPS + Revenue side-by-side)
    # ══════════════════════════════════════════════════════════════════════
    ax3l = fig.add_subplot(gs[2, 0])
    ax3l.set_facecolor(BG)

    eps_rm = rolling.get("eps")
    rev_rm = rolling.get("revenue")
    eps_si = eps_rm.get("seasonal_index") if eps_rm else None
    rev_si = rev_rm.get("seasonal_index") if rev_rm else None
    has_seasonal = eps_si or rev_si

    if has_seasonal:
        q_names = ["Q1", "Q2", "Q3", "Q4"]
        bar_x = np.arange(len(q_names))
        bar_w = 0.35

        if eps_si:
            eps_vals_s = [eps_si.get(q, 1.0) for q in q_names]
            eps_colors = [ACCENT_RED if v < 0.85 else ACCENT_GREEN if v > 1.15
                          else ACCENT_BLUE for v in eps_vals_s]
            ax3l.bar(bar_x - bar_w / 2, eps_vals_s, width=bar_w, color=eps_colors,
                     alpha=0.65, zorder=3, edgecolor=BG, linewidth=0.5, label="EPS")
            for bx, bv in zip(bar_x, eps_vals_s):
                ax3l.text(bx - bar_w / 2, bv + 0.02, f"{bv:.2f}", ha="center",
                          va="bottom", fontsize=7, color=ACCENT_BLUE, fontweight="bold")

        if rev_si:
            rev_vals_s = [rev_si.get(q, 1.0) for q in q_names]
            rev_colors = [ACCENT_RED if v < 0.85 else ACCENT_GREEN if v > 1.15
                          else ACCENT_GREEN for v in rev_vals_s]
            offset = bar_w / 2 if eps_si else 0
            ax3l.bar(bar_x + offset, rev_vals_s, width=bar_w, color=rev_colors,
                     alpha=0.45, zorder=3, edgecolor=BG, linewidth=0.5, label="Revenue")
            for bx, bv in zip(bar_x, rev_vals_s):
                ax3l.text(bx + offset, bv + 0.02, f"{bv:.2f}", ha="center",
                          va="bottom", fontsize=7, color=ACCENT_GREEN, fontweight="bold")

        ax3l.axhline(1.0, color=TEXT_DIM, linewidth=1.0, linestyle="--",
                     alpha=0.5, zorder=1)
        ax3l.set_xticks(bar_x)
        ax3l.set_xticklabels(q_names, fontsize=_TICK_SIZE, color=TEXT_DIM)

        # Rolling YoY annotations
        annot_parts = []
        for m_name, m_label, m_color, m_rm in [("eps", "EPS", ACCENT_BLUE, eps_rm),
                                                 ("revenue", "Rev", ACCENT_GREEN, rev_rm)]:
            if m_rm is None:
                continue
            ryoy = m_rm.get("rolling_yoy_latest", np.nan)
            if pd.notna(ryoy):
                annot_parts.append(f"{m_label} Roll YoY: {ryoy:+.1f}%")
        if annot_parts:
            ax3l.text(0.99, 0.97, "\n".join(annot_parts),
                      transform=ax3l.transAxes, fontsize=9,
                      color=TEXT_MID, ha="right", va="top", fontfamily="monospace",
                      bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT,
                                edgecolor=BORDER, alpha=0.85))

        ax3l.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                    edgecolor=BORDER, labelcolor=TEXT_MID)
    else:
        ax3l.text(0.5, 0.5, "Insufficient data for seasonality",
                  transform=ax3l.transAxes, ha="center", va="center",
                  fontsize=11, color=TEXT_DIM)

    ax3l.set_title("Seasonality Index — EPS & Revenue",
                   fontsize=_PANEL_TITLE, fontweight="bold",
                   color=TEXT_BRIGHT, loc="left", pad=10)
    ax3l.tick_params(axis="y", colors=TEXT_DIM, labelsize=_TICK_SIZE)
    ax3l.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax3l.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax3l.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax3l.spines[sp].set_color(BORDER)

    # ══════════════════════════════════════════════════════════════════════
    # Row 3, Right: Trailing 8Q Skewness Series
    # ══════════════════════════════════════════════════════════════════════
    ax3r = fig.add_subplot(gs[2, 1])
    ax3r.set_facecolor(BG)

    has_skew_data = False
    for m_name, m_label, m_color in [("eps", "EPS", ACCENT_BLUE),
                                      ("revenue", "Revenue", ACCENT_GREEN)]:
        m_rm = rolling.get(m_name)
        if m_rm is None:
            continue
        skew_series = m_rm.get("rolling_skew_series")
        if skew_series is None:
            continue
        valid_skew = skew_series.dropna()
        if len(valid_skew) < 2:
            continue

        x_sk = np.array([np.where(dates == d)[0][0] for d in valid_skew.index
                         if d in dates.values])
        vals_sk = valid_skew.values[:len(x_sk)]

        ax3r.plot(x_sk, vals_sk, color=m_color, linewidth=2.0,
                  marker="o", markersize=3, zorder=4, label=f"{m_label} Skew (8Q)")

        # Shade positive (green) / negative (red) regions
        ax3r.fill_between(x_sk, 0, vals_sk, where=(vals_sk > 0),
                          color=ACCENT_GREEN, alpha=0.08, zorder=2)
        ax3r.fill_between(x_sk, 0, vals_sk, where=(vals_sk < 0),
                          color=ACCENT_RED, alpha=0.08, zorder=2)

        # Annotate latest value
        if len(vals_sk) > 0:
            ax3r.annotate(f"{vals_sk[-1]:+.2f}", (x_sk[-1], vals_sk[-1]),
                          textcoords="offset points", xytext=(8, 0),
                          fontsize=_ANNOT_SIZE, color=m_color,
                          fontweight="bold", va="center")
        has_skew_data = True

    if has_skew_data:
        ax3r.axhline(0, color=TEXT_DIM, linewidth=1.0, linestyle="-", alpha=0.4, zorder=1)
        ax3r.axhline(0.5, color=ACCENT_GREEN, linewidth=0.8, linestyle="--",
                     alpha=0.3, zorder=1)
        ax3r.axhline(-0.5, color=ACCENT_RED, linewidth=0.8, linestyle="--",
                     alpha=0.3, zorder=1)
        ax3r.text(x_pos[0] - 0.3, 0.55, "pos surprise", fontsize=7,
                  color=ACCENT_GREEN, alpha=0.6, va="bottom")
        ax3r.text(x_pos[0] - 0.3, -0.55, "neg tail risk", fontsize=7,
                  color=ACCENT_RED, alpha=0.6, va="top")

    ax3r.set_title("Trailing 8Q Skewness", fontsize=_PANEL_TITLE,
                   fontweight="bold", color=TEXT_BRIGHT, loc="left", pad=10)
    _style_ax(ax3r, q_labels, x_pos)
    if has_skew_data:
        ax3r.legend(loc="upper left", fontsize=_LABEL_SIZE, facecolor=BG_LIGHT,
                    edgecolor=BORDER, labelcolor=TEXT_MID)
    else:
        ax3r.text(0.5, 0.5, "Insufficient data for skewness",
                  transform=ax3r.transAxes, ha="center", va="center",
                  fontsize=11, color=TEXT_DIM)

    _add_watermark(fig, ticker)

    # Save
    out_path = os.path.join(ticker_dir,
                            f"rolling_metrics_{ticker}_{dt.date.today()}.png")
    fig.savefig(out_path, dpi=180, facecolor=BG, bbox_inches="tight")
    print(f"  Chart 4 saved: {out_path}")
    return out_path


# ─── Orchestrator ─────────────────────────────────────────────────────────────

def plot_growth_analysis(ticker, data, results, out_dir=OUT_DIR):
    """Create all growth charts and save to ticker subfolder."""
    ticker_dir = os.path.join(out_dir, ticker)
    os.makedirs(ticker_dir, exist_ok=True)

    paths = []
    paths.append(_plot_chart1_core_fundamentals(ticker, data, results, ticker_dir))
    paths.append(_plot_chart2_deep_dive(ticker, data, results, ticker_dir))
    paths.append(_plot_chart3_price_vs_fair_value(ticker, data, results, ticker_dir))
    paths.append(_plot_chart4_rolling_metrics(ticker, data, results, ticker_dir))

    # Auto-generate ticker summary text file
    today = dt.date.today().isoformat()
    summary_path = os.path.join(ticker_dir, f"summary_{ticker}_{today}.txt")
    _write_ticker_summary(ticker, data, results, summary_path)
    print(f"  Summary saved: {summary_path}")

    return [p for p in paths if p is not None]


# ═══════════════════════════════════════════════════════════════════════════════
# Section G — Console Summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary_table(ticker, data, results):
    """Print formatted summary table to console."""
    W = 72
    print()
    print("=" * W)
    print(f"  FUNDAMENTAL GROWTH ANALYSIS — {ticker}")
    print(f"  As of {dt.date.today()}    |    Quarters analyzed: {len(data)}")
    print("=" * W)

    # ── Core metrics table ──
    header = f"  {'Metric':<10} {'Mean Grw':>9} {'Std Dev':>9} {'R²':>6} {'CV':>6} {'Z-Scr':>7} {'ACF(4)':>7}"
    print(header)
    print("  " + "─" * (W - 4))

    for metric, label in [("eps", "EPS"), ("revenue", "Revenue")]:
        m = results[metric]
        mean_g = m.get("mean_growth", np.nan)
        std_g = m.get("std_growth", np.nan)
        r2 = m.get("r2", np.nan)
        cv = m.get("cv", np.nan)
        z = m.get("zscore", np.nan)
        acf4 = m.get("acf_lag4", np.nan)

        mean_s = f"{mean_g:+.1f}%" if pd.notna(mean_g) else "  n/a"
        std_s = f"±{std_g:.1f}%" if pd.notna(std_g) else " n/a"
        r2_s = f"{r2:.2f}" if pd.notna(r2) else " n/a"
        cv_s = f"{cv:.2f}" if pd.notna(cv) else " n/a"
        z_s = f"{z:+.1f}" if pd.notna(z) else " n/a"
        acf_s = f"{acf4:+.2f}" if pd.notna(acf4) else " n/a"

        print(f"  {label:<10} {mean_s:>9} {std_s:>9} {r2_s:>6} {cv_s:>6} {z_s:>7} {acf_s:>7}")

    # ── Deceleration ──
    print()
    decel_parts = []
    for metric, label in [("eps", "EPS"), ("revenue", "Rev")]:
        d = results[metric].get("decelerating")
        decel_parts.append(f"{label}={'Yes' if d else 'No' if d is not None else '?'}")
    print(f"  Deceleration:  {', '.join(decel_parts)}")

    # ── Guidance ──
    guidance = results.get("guidance", {})
    guide_parts = []
    for key, label in [("eps_guidance_signal", "EPS"), ("rev_guidance_signal", "Rev")]:
        sig = guidance.get(key)
        if sig:
            implied = guidance.get(f"{key.split('_')[0]}_implied_yoy", np.nan)
            imp_s = f" ({implied:+.1f}%)" if pd.notna(implied) else ""
            guide_parts.append(f"{label}: {sig}{imp_s}")
    if guide_parts:
        print(f"  Guidance:      {', '.join(guide_parts)}")
    else:
        print("  Guidance:      No estimate data available")

    # ── Operating Leverage ──
    leverage = results.get("leverage", {})
    print()
    print("  " + "─" * (W - 4))
    print("  Operating Leverage & Margins:")

    for key, label in [("ebitda", "EBITDA"), ("opinc", "OpIncome")]:
        collapse = leverage.get(f"{key}_collapse")
        qtrs = leverage.get(f"{key}_collapse_qtrs", 0)
        if collapse is None:
            print(f"    {label} vs Revenue:  data unavailable")
        elif collapse:
            print(f"    {label} vs Revenue:  ⚠ COLLAPSE ({qtrs} consecutive qtrs lagging)")
        else:
            print(f"    {label} vs Revenue:  OK (trailing lag streak: {qtrs})")

    margins = results.get("margins", {})
    for key, label in [("gross_margin", "Gross Margin"), ("op_margin", "Op Margin")]:
        declining = margins.get(f"{key}_declining")
        slope = margins.get(f"{key}_slope", np.nan)
        series = margins.get(key)
        if declining is None or series is None:
            print(f"    {label}:  data unavailable")
        else:
            current = series.iloc[-1]
            status = "⚠ DECLINING" if declining else "OK"
            print(f"    {label}:  {current:.1f}% (trend: {slope:+.2f} pp/qtr) — {status}")

    # ── Composite Score ──
    print()
    print("  " + "─" * (W - 4))
    comp = results["composite"]
    score = comp["score"]
    grade = comp["grade"]
    label_text = comp["label"]
    print(f"  COMPOSITE SCORE:  {score:.1f} / 100   [{grade} — {label_text}]")

    # ── Auto-interpretation ──
    print()
    print("  Interpretation:")
    _print_interpretation(results)

    # ── Rolling / Institutional Metrics ──
    rolling = results.get("rolling", {})
    if rolling:
        print()
        print("  " + "─" * (W - 4))
        print("  ROLLING & INSTITUTIONAL METRICS (8Q window)")
        print("  " + "─" * (W - 4))

        for metric, label in [("eps", "EPS"), ("revenue", "Revenue")]:
            rm = rolling.get(metric)
            if rm is None:
                continue
            print(f"\n    {label}:")

            # Rolling YoY Growth
            ryoy = rm.get("rolling_yoy_latest", np.nan)
            if pd.notna(ryoy):
                print(f"      Rolling YoY Growth:    {ryoy:+.1f}%")

            # Slope of Rolling Avg
            rslope = rm.get("roll_slope_pct", np.nan)
            rslope_r2 = rm.get("roll_slope_r2", np.nan)
            if pd.notna(rslope):
                print(f"      Roll Avg Slope:        {rslope:+.2f}%/qtr  (R²={rslope_r2:.2f})")

            # Trend Break
            if rm.get("trend_break_significant"):
                tb_date = rm.get("trend_break_date", "?")
                tb_f = rm.get("trend_break_fstat", 0)
                s_pre = rm.get("trend_break_slope_pre", np.nan)
                s_post = rm.get("trend_break_slope_post", np.nan)
                print(f"      Trend Break:           ⚠ {tb_date}  F={tb_f:.1f}  "
                      f"(slope {s_pre:+.1f} → {s_post:+.1f})")
            else:
                print(f"      Trend Break:           none detected")

            # Rolling CV
            rcv = rm.get("rolling_cv_latest", np.nan)
            rcv_trend = rm.get("rolling_cv_trend")
            if pd.notna(rcv):
                t_s = f"  ({rcv_trend})" if rcv_trend else ""
                print(f"      Rolling CV:            {rcv:.3f}{t_s}")

            # Beat Streak
            bs = rm.get("beat_streak_current", 0)
            bmax = rm.get("beat_streak_max", 0)
            brate = rm.get("beat_rate", np.nan)
            if pd.notna(brate):
                print(f"      Beat Streak:           {bs} current  (max {bmax}, rate {brate:.0f}%)")

            # Seasonal Index
            si = rm.get("seasonal_index")
            if si:
                parts = [f"{k}={v:.2f}" for k, v in si.items()]
                print(f"      Seasonal Index:        {', '.join(parts)}")
                sw = rm.get("seasonal_weakest")
                ss = rm.get("seasonal_strongest")
                if sw and ss:
                    print(f"      Seasonal Bias:         weakest={sw[0]} ({sw[1]:.2f}), "
                          f"strongest={ss[0]} ({ss[1]:.2f})")

            # Rolling R²
            rr2 = rm.get("rolling_r2_latest", np.nan)
            rr2_avg = rm.get("rolling_r2_mean", np.nan)
            if pd.notna(rr2):
                print(f"      Rolling R²:            {rr2:.3f}  (avg={rr2_avg:.3f})")

            # Forecast Error Decay
            mae4 = rm.get("forecast_mae_4q", np.nan)
            mae8 = rm.get("forecast_mae_8q", np.nan)
            opt = rm.get("optimal_window")
            if pd.notna(mae4) or pd.notna(mae8):
                m4s = f"{mae4:.1f}%" if pd.notna(mae4) else "n/a"
                m8s = f"{mae8:.1f}%" if pd.notna(mae8) else "n/a"
                print(f"      Forecast MAE:          4Q={m4s}, 8Q={m8s}  (best: {opt or '?'})")

            # Rolling Skewness (full history + trailing 8Q)
            rskew = rm.get("rolling_skewness", np.nan)
            rskew_8q = rm.get("rolling_skew_latest", np.nan)
            if pd.notna(rskew):
                skew_label = "negative tail risk" if rskew < -0.5 else "positive surprise bias" if rskew > 0.5 else "symmetric"
                trail_s = f",  trailing 8Q={rskew_8q:+.2f}" if pd.notna(rskew_8q) else ""
                print(f"      Skewness (full):       {rskew:+.2f}  ({skew_label}){trail_s}")

        # Growth Quality Ratio (cross-metric)
        gq = rolling.get("growth_quality")
        if gq and gq.get("label") != "N/A":
            src = gq.get("source", "rolling_yoy")
            src_label = "roll YoY" if src == "rolling_yoy" else "slope%"
            eps_m = gq.get("eps_metric", np.nan)
            rev_m = gq.get("rev_metric", np.nan)
            eps_s = f"{eps_m:+.1f}%" if pd.notna(eps_m) else "n/a"
            rev_s = f"{rev_m:+.1f}%" if pd.notna(rev_m) else "n/a"
            print(f"\n    Growth Quality:          {gq['label']}  "
                  f"(EPS {eps_s} / Rev {rev_s}, {src_label}, ratio={gq['ratio']:.2f}x)")

    print("=" * W)
    print()


def _print_interpretation(results):
    """Generate rule-based interpretation text."""
    notes = []

    # Best metric by R²
    r2_vals = {m: results[m].get("r2", 0) for m in ["eps", "revenue"]}
    best = max(r2_vals, key=lambda k: r2_vals[k] if pd.notna(r2_vals[k]) else -1)
    best_r2 = r2_vals[best]
    best_cv = results[best].get("cv", np.nan)
    if pd.notna(best_r2):
        notes.append(f"    - {best.upper()} growth is the most consistent metric "
                     f"(R²={best_r2:.2f}" +
                     (f", CV={best_cv:.2f})" if pd.notna(best_cv) else ")"))

    # Peak z-score warnings
    for metric in ["eps", "revenue"]:
        z = results[metric].get("zscore", 0)
        if pd.notna(z) and abs(z) > 2.0:
            direction = "elevated" if z > 0 else "depressed"
            notes.append(f"    - {metric.upper()} z-score of {z:+.1f} suggests "
                         f"current level is {direction} — monitor")

    # Deceleration
    decel_metrics = [m for m in ["eps", "revenue"]
                     if results[m].get("decelerating")]
    if len(decel_metrics) >= 2:
        names = " and ".join([m.upper() for m in decel_metrics])
        notes.append(f"    - {names} both showing deceleration (last 4 qtrs vs prior 4)")
    elif len(decel_metrics) == 1:
        notes.append(f"    - {decel_metrics[0].upper()} showing growth deceleration")

    # Cyclicality signal
    for metric in ["eps", "revenue"]:
        acf4 = results[metric].get("acf_lag4", 0)
        if pd.notna(acf4) and acf4 < -0.3:
            notes.append(f"    - {metric.upper()} shows cyclical pattern "
                         f"(ACF lag-4 = {acf4:.2f})")

    # Leverage collapse
    leverage = results.get("leverage", {})
    if leverage.get("ebitda_collapse"):
        notes.append("    - ⚠ EBITDA growing slower than revenue — operating leverage collapsing")
    if leverage.get("opinc_collapse"):
        notes.append("    - ⚠ Operating Income growing slower than revenue")

    # Margin compression
    margins = results.get("margins", {})
    if margins.get("gross_margin_declining"):
        notes.append(f"    - ⚠ Gross margins compressing "
                     f"({margins['gross_margin_slope']:+.2f} pp/qtr)")
    if margins.get("op_margin_declining"):
        notes.append(f"    - ⚠ Operating margins compressing "
                     f"({margins['op_margin_slope']:+.2f} pp/qtr)")

    # Guidance
    guidance = results.get("guidance", {})
    for key, label in [("eps_guidance_signal", "EPS"), ("rev_guidance_signal", "Revenue")]:
        sig = guidance.get(key)
        if sig == "ACCELERATING":
            notes.append(f"    - ✓ {label} guidance implies incoming acceleration")
        elif sig == "DECELERATING":
            notes.append(f"    - ⚠ {label} guidance implies incoming deceleration")

    # Overall verdict
    score = results["composite"]["score"]
    if score >= 70:
        notes.append("    - Overall: strong genuine growth traits across metrics")
    elif score >= 55:
        notes.append("    - Overall: growth profile is promising but watch for cracks")
    elif score >= 40:
        notes.append("    - Overall: mixed signals — could be late-cycle or sector rotation")
    else:
        notes.append("    - Overall: significant cyclical or peak-earnings characteristics")

    if not notes:
        notes.append("    - Insufficient data for detailed interpretation")

    for n in notes:
        print(n)


# ═══════════════════════════════════════════════════════════════════════════════
# Section H — CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def _run_backtest(ticker, n_snapshots, quarters_per_window, out_dir):
    """Generate analysis charts for each of the last N earnings quarters.

    Fetches all available data once, then for each snapshot truncates to
    only the quarters that would have been available at that earnings date.
    Each snapshot uses a rolling window of `quarters_per_window` quarters
    ending at the snapshot date.
    """
    # Fetch enough data to cover the window + backtest depth
    total_needed = quarters_per_window + n_snapshots
    data_all, estimates = fetch_quarterly_data(ticker, n_quarters=total_needed)
    if data_all is None:
        print(f"  SKIPPED: Could not fetch data for {ticker}")
        return

    n_available = len(data_all)
    if n_available < 5 + n_snapshots:
        print(f"  SKIPPED: Need at least {5 + n_snapshots} quarters for "
              f"{n_snapshots}-quarter backtest, but only have {n_available}.")
        return

    # The last N quarter-end dates are our snapshot points
    snapshot_dates = data_all.index[-n_snapshots:]

    ticker_dir = os.path.join(out_dir, ticker, "backtest")
    os.makedirs(ticker_dir, exist_ok=True)

    print(f"  Running {n_snapshots}-quarter backtest for {ticker}")
    print(f"  Full data: {_fmt_quarter(data_all.index[0])} → "
          f"{_fmt_quarter(data_all.index[-1])}  ({n_available} quarters)")
    print()

    for i, snap_date in enumerate(snapshot_dates):
        # Truncate: only data available up to and including this date
        data_slice = data_all.loc[:snap_date]
        # Apply the rolling window (keep at most quarters_per_window)
        if len(data_slice) > quarters_per_window:
            data_slice = data_slice.iloc[-quarters_per_window:]

        q_label = _fmt_quarter(snap_date)
        n_q = len(data_slice)

        if n_q < 5:
            print(f"  [{q_label}] Only {n_q} quarters — skipping (need >= 5)")
            continue

        # Run analysis (no estimates for historical snapshots — they'd be stale)
        results = analyze_ticker(data_slice, {})

        # Generate both charts with sequence number + quarter in filename
        # Sequence prefix ensures files sort chronologically in file explorers
        seq = i + 1  # 1-based
        q_tag = q_label.replace("'", "")  # e.g. Q1'26 → Q126

        # Chart 1: Core Fundamentals
        fund_out = os.path.join(ticker_dir,
                                f"{seq:02d}a_fundamentals_{ticker}_{q_tag}.png")
        path1 = _plot_chart1_core_fundamentals(ticker, data_slice, results, ticker_dir)
        if os.path.exists(path1) and path1 != fund_out:
            if os.path.exists(fund_out):
                os.remove(fund_out)
            os.rename(path1, fund_out)

        # Chart 2: Deep Dive Analysis
        anal_out = os.path.join(ticker_dir,
                                f"{seq:02d}b_analysis_{ticker}_{q_tag}.png")
        path2 = _plot_chart2_deep_dive(ticker, data_slice, results, ticker_dir)
        if os.path.exists(path2) and path2 != anal_out:
            if os.path.exists(anal_out):
                os.remove(anal_out)
            os.rename(path2, anal_out)

        # Summary text file
        sum_out = os.path.join(ticker_dir,
                               f"{seq:02d}c_summary_{ticker}_{q_tag}.txt")
        _write_ticker_summary(ticker, data_slice, results, sum_out)

        plt.close("all")

        comp = results["composite"]
        score = comp["score"]
        grade = comp["grade"]
        print(f"  [{q_label}]  {n_q}Q window  |  Score: {score:.0f} [{grade}]")

    print(f"\n  Backtest complete: {len(snapshot_dates)} snapshots saved to "
          f"{ticker_dir}/")


def main():
    ap = argparse.ArgumentParser(
        description="Genuine Growth vs. Cyclical Peak Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python analyze_fundamentals.py NVDA
    python analyze_fundamentals.py NVDA AAPL MSFT
    python analyze_fundamentals.py NVDA --quarters 28 --no-plot
        """,
    )
    ap.add_argument("tickers", nargs="*", help="Ticker symbol(s)")
    ap.add_argument("--quarters", type=int, default=QUARTERS_NEEDED,
                    help=f"Number of quarters to analyze (default {QUARTERS_NEEDED})")
    ap.add_argument("--out", type=str, default=OUT_DIR,
                    help=f"Output directory for PNG files (default: {OUT_DIR}/)")
    ap.add_argument("--no-plot", action="store_true",
                    help="Print summary table only, skip chart generation")
    ap.add_argument("--backtest", type=int, default=0, metavar="N",
                    help="Generate analysis chart for each of the last N earnings "
                         "quarters (time-travel mode)")
    args = ap.parse_args()

    tickers = args.tickers
    if not tickers:
        ap.error("Provide at least one ticker symbol")

    tickers = [t.upper() for t in tickers]

    all_chart_paths = []

    for ticker in tickers:
        print(f"\n{'─' * 40}")
        print(f"  Fetching data for {ticker}...")
        print(f"{'─' * 40}")

        if args.backtest > 0:
            _run_backtest(ticker, args.backtest, args.quarters, args.out)
            continue

        data, estimates = fetch_quarterly_data(ticker, n_quarters=args.quarters)
        if data is None:
            print(f"  SKIPPED: Could not fetch data for {ticker}")
            continue

        print(f"  Got {len(data)} quarters: {_fmt_quarter(data.index[0])} → "
              f"{_fmt_quarter(data.index[-1])}")

        results = analyze_ticker(data, estimates)
        print_summary_table(ticker, data, results)

        if not args.no_plot:
            paths = plot_growth_analysis(ticker, data, results, out_dir=args.out)
            all_chart_paths.extend(paths)

    # Open all saved charts in the default image viewer
    if all_chart_paths:
        print(f"\n  Opening {len(all_chart_paths)} chart(s)...")
        for p in all_chart_paths:
            try:
                os.startfile(p)
            except Exception as e:
                print(f"  Could not open {p}: {e}")


if __name__ == "__main__":
    main()
