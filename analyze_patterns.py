"""
analyze_patterns.py — Backtest vs Forward Returns Pattern Finder

For each backtested ticker, reads the summary files to extract:
  - Composite score, grade
  - OM slope, OM level
  - 5 component scores
  - Flags (leverage collapse, margin declining, etc.)
  - Archetype classification
  - Rules triggered

Then fetches forward 1M, 3M, 6M returns from each snapshot date
using yfinance, and runs statistical analysis to find patterns.

Usage:
    python analyze_patterns.py
"""

import os
import re
import json
import glob
import datetime as dt
import warnings
import sys

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

# Force UTF-8 stdout on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def parse_summary_file(filepath):
    """Parse a summary .txt file and extract structured metrics."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    rec = {}

    # Ticker
    m = re.search(r"TICKER SUMMARY:\s+(\S+)", text)
    rec["ticker"] = m.group(1) if m else None

    # Quarter
    m = re.search(r"\|\s+(Q\d'\d+)", text)
    rec["quarter"] = m.group(1) if m else None

    # Num quarters
    m = re.search(r"\|\s+(\d+)\s+quarters", text)
    rec["n_quarters"] = int(m.group(1)) if m else None

    # Score and grade
    m = re.search(r"Score:\s+([\d.]+)/100\s+\[(\w+)\]", text)
    if m:
        rec["score"] = float(m.group(1))
        rec["grade"] = m.group(2)
    else:
        rec["score"] = None
        rec["grade"] = None

    # OM Slope
    m = re.search(r"OM Slope:\s+([\+\-]?[\d.]+)\s+pp/qtr", text)
    rec["om_slope"] = float(m.group(1)) if m else None

    # OM Level
    m = re.search(r"OM Level:\s+([\+\-]?[\d.]+)%", text)
    rec["om_level"] = float(m.group(1)) if m else None

    # GM Level
    m = re.search(r"GM Level:\s+([\d.]+)%", text)
    rec["gm_level"] = float(m.group(1)) if m else None

    # Rev Growth
    m = re.search(r"Rev Growth:\s+([\+\-]?[\d.]+)%\s+avg YoY", text)
    rec["rev_growth"] = float(m.group(1)) if m else None

    # Rev R2
    m = re.search(r"Rev Growth:.*R2=([\d.]+)", text)
    rec["rev_r2"] = float(m.group(1)) if m else None

    # Rev CV
    m = re.search(r"Rev Growth:.*CV=([\d.]+)", text)
    rec["rev_cv"] = float(m.group(1)) if m else None

    # EPS Growth
    m = re.search(r"EPS Growth:\s+([\+\-]?[\d.]+)%\s+avg YoY", text)
    rec["eps_growth"] = float(m.group(1)) if m else None

    # Component scores
    for comp_name, key in [("Consistency", "comp_consistency"),
                           ("Growth Positivity", "comp_growth_pos"),
                           ("Deceleration", "comp_deceleration"),
                           ("Peak Zscore", "comp_peak_z"),
                           ("Cyclicality", "comp_cyclicality")]:
        m = re.search(rf"{comp_name}\s+([\d.]+)", text)
        rec[key] = float(m.group(1)) if m else None

    # Archetype
    m = re.search(r"Type:\s+(.+?)(?:\n|$)", text)
    rec["archetype"] = m.group(1).strip() if m else None

    # Signal
    m = re.search(r"Signal:\s+(.+?)(?:\n|$)", text)
    rec["signal"] = m.group(1).strip() if m else None

    # Rules triggered
    rules = re.findall(r"(R\d+)\s+([\w/]+)\s+(.+?)(?:\n|$)", text)
    rec["rules"] = [(r[0], r[1], r[2].strip()) for r in rules]
    rec["rule_ids"] = [r[0] for r in rules]

    # Flags
    flags = re.findall(r"!\s+(.+?)(?:\n|$)", text)
    rec["flags"] = [f.strip() for f in flags]
    rec["has_leverage_collapse"] = any("Leverage Collapse" in f for f in rec["flags"])
    rec["has_margin_decline"] = any("Margin Declining" in f for f in rec["flags"])

    return rec


def quarter_to_date(q_str):
    """Convert 'Q1'26' or 'Q126' to approximate quarter-end date."""
    # Handle both Q1'26 and Q126 formats
    m = re.match(r"Q(\d)'?(\d{2})", q_str)
    if not m:
        return None
    q_num = int(m.group(1))
    year = 2000 + int(m.group(2))
    # Quarter end months: Q1=Mar, Q2=Jun, Q3=Sep, Q4=Dec
    month = q_num * 3
    # Last day of quarter-end month
    if month in (3, 12):
        day = 31
    elif month in (6, 9):
        day = 30
    else:
        day = 28
    return dt.date(year, month, day)


def fetch_price_data(ticker, start_date, end_date):
    """Fetch adjusted close prices for a ticker."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(start=start_date.isoformat(),
                        end=end_date.isoformat(),
                        auto_adjust=True)
        if hist.empty:
            return None
        # Remove timezone info to avoid comparison issues
        prices = hist["Close"]
        if prices.index.tz is not None:
            prices.index = prices.index.tz_localize(None)
        return prices
    except Exception:
        return None


def compute_forward_returns(ticker, snapshot_date, periods_months=[1, 3, 6]):
    """Compute forward returns from snapshot date."""
    # Add buffer: earnings typically reported ~1 month after quarter end
    # So we measure from ~30 days after quarter end
    entry_date = snapshot_date + dt.timedelta(days=35)
    end_date = snapshot_date + dt.timedelta(days=365)  # fetch up to 1 year

    prices = fetch_price_data(ticker, entry_date - dt.timedelta(days=10), end_date)
    if prices is None or len(prices) < 5:
        return {}

    # Entry price: first available price after entry_date
    entry_prices = prices[prices.index >= pd.Timestamp(entry_date)]
    if len(entry_prices) == 0:
        entry_prices = prices
    entry_price = entry_prices.iloc[0]

    returns = {}
    for months in periods_months:
        target_date = entry_date + dt.timedelta(days=months * 30)
        # Find closest price to target date
        future_prices = prices[prices.index >= pd.Timestamp(target_date - dt.timedelta(days=5))]
        future_prices = future_prices[future_prices.index <= pd.Timestamp(target_date + dt.timedelta(days=10))]
        if len(future_prices) > 0:
            exit_price = future_prices.iloc[0]
            returns[f"fwd_{months}m"] = ((exit_price - entry_price) / entry_price) * 100
        else:
            returns[f"fwd_{months}m"] = None

    returns["entry_price"] = float(entry_price)
    returns["entry_date"] = entry_date.isoformat()
    return returns


def collect_all_data():
    """Scan all backtest summary files and build a master DataFrame."""
    records = []

    # Find all backtest summary files
    pattern = os.path.join(OUT_DIR, "*", "backtest", "*c_summary_*.txt")
    files = sorted(glob.glob(pattern))

    # Also find current (non-backtest) summaries
    pattern2 = os.path.join(OUT_DIR, "*", "summary_*.txt")
    files2 = sorted(glob.glob(pattern2))

    all_files = files + files2
    print(f"Found {len(files)} backtest summaries + {len(files2)} current summaries")

    seen = set()
    for fpath in all_files:
        rec = parse_summary_file(fpath)
        if rec["ticker"] is None or rec["score"] is None:
            continue

        # Dedup: ticker + quarter
        key = f"{rec['ticker']}_{rec['quarter']}"
        if key in seen:
            continue
        seen.add(key)

        rec["source_file"] = fpath
        rec["is_backtest"] = "backtest" in fpath
        records.append(rec)

    print(f"Parsed {len(records)} unique ticker-quarter observations")
    return records


def enrich_with_returns(records):
    """Add forward returns to each record."""
    # Group by ticker to minimize API calls
    by_ticker = {}
    for rec in records:
        ticker = rec["ticker"]
        if ticker not in by_ticker:
            by_ticker[ticker] = []
        by_ticker[ticker].append(rec)

    total = len(records)
    done = 0
    for ticker, recs in sorted(by_ticker.items()):
        print(f"  Fetching returns for {ticker} ({len(recs)} snapshots)...", end="", flush=True)
        for rec in recs:
            q_date = quarter_to_date(rec["quarter"])
            if q_date is None:
                done += 1
                continue
            rets = compute_forward_returns(ticker, q_date)
            rec.update(rets)
            done += 1
        print(f" done ({done}/{total})")

    return records


def run_analysis(df):
    """Run statistical analysis on the enriched DataFrame."""
    output_lines = []

    def p(line=""):
        output_lines.append(line)
        print(line)

    p("=" * 80)
    p("  PATTERN ANALYSIS: Backtest Metrics vs Forward Returns")
    p(f"  {len(df)} observations across {df['ticker'].nunique()} tickers")
    p("=" * 80)

    # ── 1. Score vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  1. COMPOSITE SCORE vs FORWARD RETURNS")
    p("─" * 80)

    for period in ["fwd_1m", "fwd_3m", "fwd_6m"]:
        valid = df.dropna(subset=["score", period])
        if len(valid) < 10:
            p(f"  {period}: insufficient data ({len(valid)} obs)")
            continue
        r, pval = stats.spearmanr(valid["score"], valid[period])
        p(f"  {period}: Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

        # Score buckets
        bins = [(0, 25, "F (0-25)"), (25, 40, "D (25-40)"),
                (40, 55, "C (40-55)"), (55, 70, "B (55-70)"), (70, 100, "A (70-100)")]
        p(f"    {'Grade':<12} {'N':>4} {'Mean':>8} {'Median':>8} {'Std':>8} {'Win%':>6}")
        for lo, hi, label in bins:
            subset = valid[(valid["score"] >= lo) & (valid["score"] < hi)]
            if len(subset) >= 3:
                mean_r = subset[period].mean()
                med_r = subset[period].median()
                std_r = subset[period].std()
                win_pct = (subset[period] > 0).mean() * 100
                p(f"    {label:<12} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {std_r:>8.1f} {win_pct:>5.0f}%")

    # ── 2. OM Slope vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  2. OM SLOPE vs FORWARD RETURNS")
    p("─" * 80)

    for period in ["fwd_1m", "fwd_3m", "fwd_6m"]:
        valid = df.dropna(subset=["om_slope", period])
        if len(valid) < 10:
            continue
        r, pval = stats.spearmanr(valid["om_slope"], valid[period])
        p(f"  {period}: Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

        # OM slope direction buckets
        neg = valid[valid["om_slope"] < -1]
        flat = valid[(valid["om_slope"] >= -1) & (valid["om_slope"] <= 1)]
        pos = valid[(valid["om_slope"] > 1) & (valid["om_slope"] <= 5)]
        strong = valid[valid["om_slope"] > 5]

        p(f"    {'Bucket':<20} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
        for label, subset in [("Negative (<-1)", neg), ("Flat (-1 to +1)", flat),
                              ("Positive (+1 to +5)", pos), ("Strong (>+5)", strong)]:
            if len(subset) >= 3:
                mean_r = subset[period].mean()
                med_r = subset[period].median()
                win_pct = (subset[period] > 0).mean() * 100
                p(f"    {label:<20} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 3. OM Level vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  3. OM LEVEL vs FORWARD RETURNS")
    p("─" * 80)

    for period in ["fwd_1m", "fwd_3m", "fwd_6m"]:
        valid = df.dropna(subset=["om_level", period])
        if len(valid) < 10:
            continue
        r, pval = stats.spearmanr(valid["om_level"], valid[period])
        p(f"  {period}: Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

        # OM level buckets
        bins = [(-999, -50, "Deep loss (<-50%)"), (-50, -10, "Loss (-50% to -10%)"),
                (-10, 5, "Near break-even"), (5, 20, "Moderate (5-20%)"),
                (20, 40, "Strong (20-40%)"), (40, 100, "Very strong (>40%)")]
        p(f"    {'Bucket':<25} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
        for lo, hi, label in bins:
            subset = valid[(valid["om_level"] >= lo) & (valid["om_level"] < hi)]
            if len(subset) >= 3:
                mean_r = subset[period].mean()
                med_r = subset[period].median()
                win_pct = (subset[period] > 0).mean() * 100
                p(f"    {label:<25} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 4. Component Scores vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  4. COMPONENT SCORES vs FORWARD RETURNS (3M)")
    p("─" * 80)

    period = "fwd_3m"
    comp_cols = ["comp_consistency", "comp_growth_pos", "comp_deceleration",
                 "comp_peak_z", "comp_cyclicality"]
    comp_names = ["Consistency", "Growth Positivity", "Deceleration",
                  "Peak Z-Score", "Cyclicality"]

    for col, name in zip(comp_cols, comp_names):
        valid = df.dropna(subset=[col, period])
        if len(valid) < 10:
            continue
        r, pval = stats.spearmanr(valid[col], valid[period])
        # Also split high vs low
        high = valid[valid[col] >= 0.6]
        low = valid[valid[col] < 0.4]
        h_mean = high[period].mean() if len(high) >= 3 else float("nan")
        l_mean = low[period].mean() if len(low) >= 3 else float("nan")
        p(f"  {name:<20} r={r:+.3f} p={pval:.3f} | High(>=0.6): {h_mean:+.1f}% (n={len(high)}) | Low(<0.4): {l_mean:+.1f}% (n={len(low)})")

    # ── 5. Flags vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  5. FLAGS / WARNINGS vs FORWARD RETURNS (3M)")
    p("─" * 80)

    for flag_col, flag_name in [("has_leverage_collapse", "Leverage Collapse"),
                                ("has_margin_decline", "Margin Declining")]:
        valid = df.dropna(subset=[period])
        flagged = valid[valid[flag_col] == True]
        clean = valid[valid[flag_col] == False]
        if len(flagged) >= 5 and len(clean) >= 5:
            t_stat, t_pval = stats.ttest_ind(flagged[period].dropna(), clean[period].dropna())
            p(f"  {flag_name}:")
            p(f"    Flagged:  mean={flagged[period].mean():+.1f}%, n={len(flagged)}, win%={100*(flagged[period]>0).mean():.0f}%")
            p(f"    Clean:    mean={clean[period].mean():+.1f}%, n={len(clean)}, win%={100*(clean[period]>0).mean():.0f}%")
            p(f"    t-test:   t={t_stat:.2f}, p={t_pval:.4f}")

    # ── 6. OM Slope Direction + OM Level Interaction ──
    p("\n" + "─" * 80)
    p("  6. OM SLOPE x OM LEVEL INTERACTION (3M returns)")
    p("─" * 80)

    valid = df.dropna(subset=["om_slope", "om_level", "fwd_3m"])
    if len(valid) >= 20:
        # 2x2 matrix: slope (neg/pos) x level (neg/pos)
        combos = [
            ("Slope- / Level-", valid[(valid["om_slope"] < 0) & (valid["om_level"] < 0)]),
            ("Slope- / Level+", valid[(valid["om_slope"] < 0) & (valid["om_level"] >= 0)]),
            ("Slope+ / Level-", valid[(valid["om_slope"] > 0) & (valid["om_level"] < 0)]),
            ("Slope+ / Level+", valid[(valid["om_slope"] > 0) & (valid["om_level"] >= 0)]),
        ]
        p(f"    {'Combo':<20} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
        for label, subset in combos:
            if len(subset) >= 3:
                mean_r = subset["fwd_3m"].mean()
                med_r = subset["fwd_3m"].median()
                win_pct = (subset["fwd_3m"] > 0).mean() * 100
                p(f"    {label:<20} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 7. Score Change (Delta) vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  7. SCORE CHANGE (DELTA) vs FORWARD RETURNS")
    p("─" * 80)

    # For backtest data, compute score change between consecutive snapshots
    bt = df[df["is_backtest"]].sort_values(["ticker", "quarter"])
    deltas = []
    for ticker, group in bt.groupby("ticker"):
        group = group.sort_index()
        for i in range(1, len(group)):
            prev = group.iloc[i - 1]
            curr = group.iloc[i]
            if pd.notna(prev["score"]) and pd.notna(curr["score"]):
                delta_score = curr["score"] - prev["score"]
                rec = curr.to_dict()
                rec["score_delta"] = delta_score
                deltas.append(rec)

    if deltas:
        delta_df = pd.DataFrame(deltas)
        for period in ["fwd_1m", "fwd_3m"]:
            valid = delta_df.dropna(subset=["score_delta", period])
            if len(valid) < 10:
                continue
            r, pval = stats.spearmanr(valid["score_delta"], valid[period])
            p(f"  {period}: Score Delta Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

            # Buckets
            big_drop = valid[valid["score_delta"] < -10]
            small_drop = valid[(valid["score_delta"] >= -10) & (valid["score_delta"] < 0)]
            small_rise = valid[(valid["score_delta"] >= 0) & (valid["score_delta"] <= 10)]
            big_rise = valid[valid["score_delta"] > 10]

            p(f"    {'Delta Bucket':<20} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
            for label, subset in [("Big drop (<-10)", big_drop),
                                  ("Small drop (-10,0)", small_drop),
                                  ("Small rise (0,+10)", small_rise),
                                  ("Big rise (>+10)", big_rise)]:
                if len(subset) >= 3:
                    mean_r = subset[period].mean()
                    med_r = subset[period].median()
                    win_pct = (subset[period] > 0).mean() * 100
                    p(f"    {label:<20} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 8. Revenue Growth vs Forward Returns ──
    p("\n" + "─" * 80)
    p("  8. REVENUE GROWTH vs FORWARD RETURNS")
    p("─" * 80)

    for period in ["fwd_3m", "fwd_6m"]:
        valid = df.dropna(subset=["rev_growth", period])
        if len(valid) < 10:
            continue
        r, pval = stats.spearmanr(valid["rev_growth"], valid[period])
        p(f"  {period}: Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

        bins = [(-999, 0, "Negative"), (0, 15, "Low (0-15%)"),
                (15, 30, "Moderate (15-30%)"), (30, 60, "High (30-60%)"),
                (60, 9999, "Hyper (>60%)")]
        p(f"    {'Bucket':<20} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
        for lo, hi, label in bins:
            subset = valid[(valid["rev_growth"] >= lo) & (valid["rev_growth"] < hi)]
            if len(subset) >= 3:
                mean_r = subset[period].mean()
                med_r = subset[period].median()
                win_pct = (subset[period] > 0).mean() * 100
                p(f"    {label:<20} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 8b. VOLATILITY-ADJUSTED GROWTH vs FORWARD RETURNS ──
    p("\n" + "─" * 80)
    p("  8b. VOLATILITY-ADJUSTED GROWTH vs FORWARD RETURNS")
    p("      (Does low-volatility growth outperform high-volatility growth?)")
    p("─" * 80)

    # Revenue: growth / CV = volatility-adjusted growth (Sharpe-like)
    for period in ["fwd_3m", "fwd_6m"]:
        valid = df.dropna(subset=["rev_growth", "rev_cv", period])
        valid = valid[valid["rev_cv"] > 0]  # avoid div by zero
        if len(valid) < 10:
            p(f"  {period}: insufficient data for vol-adjusted analysis")
            continue

        valid = valid.copy()
        valid["rev_growth_vol_adj"] = valid["rev_growth"] / valid["rev_cv"]

        r, pval = stats.spearmanr(valid["rev_growth_vol_adj"], valid[period])
        p(f"\n  Revenue Growth / CV (vol-adjusted) vs {period}:")
        p(f"    Spearman r={r:.3f}, p={pval:.4f}, n={len(valid)}")

        # Compare: raw growth vs vol-adjusted growth correlation
        r_raw, p_raw = stats.spearmanr(valid["rev_growth"], valid[period])
        p(f"    (Raw growth correlation: r={r_raw:.3f}, p={p_raw:.4f})")
        if abs(r) > abs(r_raw):
            p(f"    --> Vol-adjusted is MORE predictive than raw growth")
        else:
            p(f"    --> Raw growth is MORE predictive than vol-adjusted")

        # Quartile analysis
        valid["va_quartile"] = pd.qcut(valid["rev_growth_vol_adj"], 4, labels=["Q1(worst)", "Q2", "Q3", "Q4(best)"], duplicates="drop")
        p(f"    {'Quartile':<15} {'N':>4} {'Mean Grw':>9} {'Mean CV':>8} {'Mean Ret':>9} {'Win%':>6}")
        for q_label in ["Q1(worst)", "Q2", "Q3", "Q4(best)"]:
            subset = valid[valid["va_quartile"] == q_label]
            if len(subset) >= 2:
                p(f"    {q_label:<15} {len(subset):>4} {subset['rev_growth'].mean():>+9.1f}% "
                  f"{subset['rev_cv'].mean():>8.2f} {subset[period].mean():>+9.1f}% "
                  f"{100*(subset[period]>0).mean():>5.0f}%")

    # Also test: high growth + low CV vs high growth + high CV
    valid = df.dropna(subset=["rev_growth", "rev_cv", "fwd_3m"])
    valid = valid[valid["rev_growth"] > 15]  # only growers
    if len(valid) >= 10:
        med_cv = valid["rev_cv"].median()
        low_vol = valid[valid["rev_cv"] <= med_cv]
        high_vol = valid[valid["rev_cv"] > med_cv]
        p(f"\n  Among growers (rev >15%): Low vol vs High vol (3M)")
        p(f"    Low CV (<=median {med_cv:.2f}):  n={len(low_vol)}, "
          f"mean ret={low_vol['fwd_3m'].mean():+.1f}%, "
          f"win%={100*(low_vol['fwd_3m']>0).mean():.0f}%")
        p(f"    High CV (>median {med_cv:.2f}): n={len(high_vol)}, "
          f"mean ret={high_vol['fwd_3m'].mean():+.1f}%, "
          f"win%={100*(high_vol['fwd_3m']>0).mean():.0f}%")
        if len(low_vol) >= 5 and len(high_vol) >= 5:
            t_stat, t_pval = stats.ttest_ind(low_vol["fwd_3m"].dropna(), high_vol["fwd_3m"].dropna())
            p(f"    t-test: t={t_stat:.2f}, p={t_pval:.4f}")

    # EPS: same analysis
    valid = df.dropna(subset=["eps_growth", "fwd_3m"])
    if len(valid) >= 10 and "comp_consistency" in valid.columns:
        valid2 = valid.dropna(subset=["comp_consistency"])
        if len(valid2) >= 10:
            # Consistency is our proxy for growth quality/stability
            med_con = valid2["comp_consistency"].median()
            low_con = valid2[valid2["comp_consistency"] <= med_con]
            high_con = valid2[valid2["comp_consistency"] > med_con]
            p(f"\n  EPS Growth by Consistency Score (proxy for growth stability):")
            p(f"    High Consistency (>{med_con:.2f}): n={len(high_con)}, "
              f"mean ret={high_con['fwd_3m'].mean():+.1f}%, "
              f"win%={100*(high_con['fwd_3m']>0).mean():.0f}%")
            p(f"    Low Consistency (<={med_con:.2f}):  n={len(low_con)}, "
              f"mean ret={low_con['fwd_3m'].mean():+.1f}%, "
              f"win%={100*(low_con['fwd_3m']>0).mean():.0f}%")

    # R2 as quality metric
    valid = df.dropna(subset=["rev_r2", "rev_growth", "fwd_3m"])
    valid = valid[valid["rev_growth"] > 0]  # only growers
    if len(valid) >= 10:
        med_r2 = valid["rev_r2"].median()
        high_r2 = valid[valid["rev_r2"] >= med_r2]
        low_r2 = valid[valid["rev_r2"] < med_r2]
        p(f"\n  Among growers: Revenue R2 (growth predictability) vs 3M returns:")
        p(f"    High R2 (>={med_r2:.2f}): n={len(high_r2)}, "
          f"mean ret={high_r2['fwd_3m'].mean():+.1f}%, "
          f"win%={100*(high_r2['fwd_3m']>0).mean():.0f}%")
        p(f"    Low R2 (<{med_r2:.2f}):  n={len(low_r2)}, "
          f"mean ret={low_r2['fwd_3m'].mean():+.1f}%, "
          f"win%={100*(low_r2['fwd_3m']>0).mean():.0f}%")

    # ── 9. Multi-factor: Best & Worst Combinations ──
    p("\n" + "─" * 80)
    p("  9. MULTI-FACTOR COMBINATIONS (3M returns)")
    p("─" * 80)

    valid = df.dropna(subset=["om_slope", "om_level", "score", "fwd_3m"])
    if len(valid) >= 20:
        combos = [
            ("Score>=55 + OM slope>0 + OM>0",
             valid[(valid["score"] >= 55) & (valid["om_slope"] > 0) & (valid["om_level"] > 0)]),
            ("Score>=55 + OM slope>0 + OM<0",
             valid[(valid["score"] >= 55) & (valid["om_slope"] > 0) & (valid["om_level"] < 0)]),
            ("Score<40 + OM slope>0",
             valid[(valid["score"] < 40) & (valid["om_slope"] > 0)]),
            ("Score<40 + OM slope<0",
             valid[(valid["score"] < 40) & (valid["om_slope"] < 0)]),
            ("OM crossing 0 (level -5 to +5, slope>0)",
             valid[(valid["om_level"] >= -5) & (valid["om_level"] <= 5) & (valid["om_slope"] > 0)]),
            ("High score + leverage collapse",
             valid[(valid["score"] >= 55) & (valid["has_leverage_collapse"] == True)]),
            ("OM slope>2 + OM>20%",
             valid[(valid["om_slope"] > 2) & (valid["om_level"] > 20)]),
            ("Rev growth>30% + OM slope<0",
             valid[(valid["rev_growth"] > 30) & (valid["om_slope"] < 0)] if "rev_growth" in valid.columns else pd.DataFrame()),
        ]

        p(f"    {'Combination':<45} {'N':>4} {'Mean':>8} {'Med':>8} {'Win%':>6}")
        for label, subset in combos:
            if len(subset) >= 3:
                mean_r = subset["fwd_3m"].mean()
                med_r = subset["fwd_3m"].median()
                win_pct = (subset["fwd_3m"] > 0).mean() * 100
                p(f"    {label:<45} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 10. Best & Worst Individual Ticker-Quarters ──
    p("\n" + "─" * 80)
    p("  10. BEST & WORST INDIVIDUAL OBSERVATIONS (3M)")
    p("─" * 80)

    valid = df.dropna(subset=["fwd_3m"])
    if len(valid) >= 10:
        top10 = valid.nlargest(15, "fwd_3m")
        bot10 = valid.nsmallest(15, "fwd_3m")

        p("\n  TOP 15:")
        p(f"    {'Ticker':<8} {'Quarter':<8} {'Score':>6} {'OM Slope':>9} {'OM Lvl':>7} {'Fwd3M':>8}")
        for _, row in top10.iterrows():
            p(f"    {row['ticker']:<8} {row['quarter'] or '?':<8} "
              f"{row['score']:>6.0f} {row.get('om_slope', 0) or 0:>+9.2f} "
              f"{row.get('om_level', 0) or 0:>+7.1f}% {row['fwd_3m']:>+8.1f}%")

        p("\n  BOTTOM 15:")
        p(f"    {'Ticker':<8} {'Quarter':<8} {'Score':>6} {'OM Slope':>9} {'OM Lvl':>7} {'Fwd3M':>8}")
        for _, row in bot10.iterrows():
            p(f"    {row['ticker']:<8} {row['quarter'] or '?':<8} "
              f"{row['score']:>6.0f} {row.get('om_slope', 0) or 0:>+9.2f} "
              f"{row.get('om_level', 0) or 0:>+7.1f}% {row['fwd_3m']:>+8.1f}%")

    # ── 11. Archetype Performance ──
    p("\n" + "─" * 80)
    p("  11. ARCHETYPE PERFORMANCE (3M)")
    p("─" * 80)

    valid = df.dropna(subset=["archetype", "fwd_3m"])
    if len(valid) >= 10:
        # Simplify archetype names
        def simplify_archetype(a):
            if a is None:
                return "Unknown"
            a = a.lower()
            if "value trap" in a or "cash burner" in a:
                return "Value Trap"
            if "margin expansion" in a:
                return "Margin Expansion"
            if "quality" in a and "decel" in a:
                return "Quality Deceleration"
            if "turnaround" in a:
                return "Turnaround"
            if "pre-revenue" in a or "pre_revenue" in a:
                return "Pre-Revenue"
            if "crypto" in a or "commodity" in a:
                return "Crypto/Commodity"
            if "pre-profit" in a or "pre_profit" in a:
                return "Pre-Profit"
            return "Other"

        valid = valid.copy()
        valid["archetype_simple"] = valid["archetype"].apply(simplify_archetype)
        p(f"    {'Archetype':<25} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
        for arch, group in valid.groupby("archetype_simple"):
            if len(group) >= 3:
                mean_r = group["fwd_3m"].mean()
                med_r = group["fwd_3m"].median()
                win_pct = (group["fwd_3m"] > 0).mean() * 100
                p(f"    {arch:<25} {len(group):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    # ── 12. Grade Transition Analysis ──
    p("\n" + "─" * 80)
    p("  12. GRADE TRANSITIONS vs FORWARD RETURNS (3M)")
    p("─" * 80)

    if deltas:
        delta_df2 = pd.DataFrame(deltas)
        # Create grade transition buckets
        valid = delta_df2.dropna(subset=["fwd_3m"])
        if len(valid) >= 10:
            # Upgrade vs downgrade
            upgrades = valid[valid["score_delta"] > 5]
            downgrades = valid[valid["score_delta"] < -5]
            stable = valid[(valid["score_delta"] >= -5) & (valid["score_delta"] <= 5)]

            p(f"    {'Transition':<20} {'N':>4} {'Mean':>8} {'Median':>8} {'Win%':>6}")
            for label, subset in [("Upgrade (>+5)", upgrades),
                                  ("Stable (-5 to +5)", stable),
                                  ("Downgrade (<-5)", downgrades)]:
                if len(subset) >= 3:
                    mean_r = subset["fwd_3m"].mean()
                    med_r = subset["fwd_3m"].median()
                    win_pct = (subset["fwd_3m"] > 0).mean() * 100
                    p(f"    {label:<20} {len(subset):>4} {mean_r:>+8.1f}% {med_r:>+8.1f}% {win_pct:>5.0f}%")

    return output_lines


def main():
    print("=" * 80)
    print("  STEP 1: Collecting all backtest summary data...")
    print("=" * 80)
    records = collect_all_data()

    if not records:
        print("  No summary files found. Run backtests first.")
        return

    print(f"\n{'=' * 80}")
    print("  STEP 2: Fetching forward returns for all ticker-quarter pairs...")
    print("=" * 80)
    records = enrich_with_returns(records)

    # Build DataFrame
    df = pd.DataFrame(records)

    # Save raw data
    raw_path = os.path.join(OUT_DIR, "pattern_analysis_raw.csv")
    export_cols = [c for c in df.columns if c not in ("rules", "flags", "source_file")]
    df[export_cols].to_csv(raw_path, index=False, encoding="utf-8")
    print(f"\n  Raw data saved: {raw_path} ({len(df)} rows)")

    print(f"\n{'=' * 80}")
    print("  STEP 3: Running statistical analysis...")
    print("=" * 80)
    output_lines = run_analysis(df)

    # Save analysis
    report_path = os.path.join(OUT_DIR, "pattern_analysis_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))
    print(f"\n  Report saved: {report_path}")


if __name__ == "__main__":
    main()
