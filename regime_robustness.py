"""
regime_robustness.py — Test whether contrarian/mean-reversion findings
are regime-specific or structural.

Approach:
1. Within-cohort analysis: Does contrarian beat momentum WITHIN each quarter?
2. Beta adjustment: Do beaten-down stocks just have higher beta?
3. Sector control: Is it just AI/semis driving the result?
4. Exclude best/worst quarter: Do findings hold without Q4'24 and Q4'25?
5. Rolling window stability: Is the contrarian signal consistent or lumpy?

Usage:
    python regime_robustness.py
"""

import os
import sys
import warnings
import datetime as dt

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
RAW_CSV = os.path.join(OUT_DIR, "pattern_analysis_raw.csv")
REPORT_PATH = os.path.join(OUT_DIR, "regime_robustness_report.txt")

# Sector mapping for our tickers (approximate — semiconductor, software, energy, etc.)
SECTOR_MAP = {
    # Semiconductors / semiconductor equipment
    "AMD": "semi", "NVDA": "semi", "MRVL": "semi", "AVGO": "semi", "MU": "semi",
    "MCHP": "semi", "LSCC": "semi", "DIOD": "semi", "MPWR": "semi", "STX": "semi",
    "WDC": "semi", "CRDO": "semi", "ARM": "semi", "ALAB": "semi", "MXL": "semi",
    "COHU": "semi", "AMBA": "semi", "ALGM": "semi", "CGNX": "semi", "GLW": "semi",
    "MTSI": "semi", "SANM": "semi", "KLIC": "semi", "AMKR": "semi", "COHR": "semi",
    "ACMR": "semi", "PDFS": "semi", "FN": "semi", "KEYS": "semi", "VIAV": "semi",
    "LASR": "semi", "LITE": "semi", "ADI": "semi", "SIMO": "semi", "TTMI": "semi",
    "ARW": "semi", "AVT": "semi", "DELL": "semi", "SNEX": "semi",
    # Software / Internet
    "RELY": "software", "FLYW": "software", "ROKU": "software", "SEZL": "software",
    "RSI": "software", "GOOGL": "software", "GOOG": "software", "SEI": "software",
    "S": "software", "TTWO": "software", "WELL": "software", "CWAN": "software",
    "OSCR": "software", "CDNA": "software",
    # Energy / Commodities
    "SM": "energy", "SUN": "energy", "KOS": "energy", "CRGY": "energy",
    "CHRD": "energy", "CVI": "energy", "NUE": "energy", "CSTM": "energy",
    "CAT": "industrial", "STRL": "industrial", "PWR": "industrial", "MTZ": "industrial",
    "NVT": "industrial", "AAON": "industrial",
    # Healthcare / Biotech
    "ESPR": "health", "KNSA": "health", "NBIX": "health", "STAA": "health",
    "LQDA": "health", "TOI": "health",
    # Other
    "CIEN": "semi", "AMSC": "semi", "FSLR": "semi",
    "COCO": "consumer", "BRCC": "consumer", "AMN": "services",
    "PLUG": "energy", "SEDG": "energy",
    "BTSG": "telecom", "VG": "software",
}


def load_data():
    df = pd.read_csv(RAW_CSV)
    # Keep only quarters with meaningful sample sizes
    main_quarters = ["Q4'24", "Q1'25", "Q2'25", "Q3'25", "Q4'25"]
    df = df[df["quarter"].isin(main_quarters)].copy()
    # Compute market-adjusted 3M return
    q_means = df.groupby("quarter")["fwd_3m"].transform("mean")
    df["adj_3m"] = df["fwd_3m"] - q_means
    df["sector"] = df["ticker"].map(SECTOR_MAP).fillna("other")
    return df


def fetch_spy_beta(ticker, end_date_str, lookback_days=365):
    """Estimate beta using 1-year daily returns vs SPY."""
    try:
        end = pd.Timestamp(end_date_str)
        start = end - pd.Timedelta(days=lookback_days)
        stock = yf.Ticker(ticker).history(start=start.isoformat(), end=end.isoformat(), auto_adjust=True)
        spy = yf.Ticker("SPY").history(start=start.isoformat(), end=end.isoformat(), auto_adjust=True)
        if len(stock) < 60 or len(spy) < 60:
            return None
        # Align dates
        stock_ret = stock["Close"].pct_change().dropna()
        spy_ret = spy["Close"].pct_change().dropna()
        if stock_ret.index.tz is not None:
            stock_ret.index = stock_ret.index.tz_localize(None)
        if spy_ret.index.tz is not None:
            spy_ret.index = spy_ret.index.tz_localize(None)
        merged = pd.DataFrame({"stock": stock_ret, "spy": spy_ret}).dropna()
        if len(merged) < 60:
            return None
        slope, _, _, _, _ = stats.linregress(merged["spy"], merged["stock"])
        return slope
    except Exception:
        return None


def section_header(title):
    return f"\n{'='*80}\n{title}\n{'='*80}\n"


def run_analysis():
    df = load_data()
    lines = []
    lines.append("=" * 80)
    lines.append("  REGIME ROBUSTNESS ANALYSIS")
    lines.append(f"  Date: {dt.date.today()}")
    lines.append(f"  Observations: {len(df)} across {df['ticker'].nunique()} tickers")
    lines.append(f"  Quarters: {sorted(df['quarter'].unique())}")
    lines.append("=" * 80)

    # =========================================================================
    # TEST 1: Within-cohort contrarian vs momentum
    # =========================================================================
    lines.append(section_header("TEST 1: CONTRARIAN vs MOMENTUM — WITHIN EACH QUARTER"))
    lines.append("If the contrarian signal is structural, it should hold WITHIN each quarter,")
    lines.append("not just across quarters. Within-quarter analysis controls for market regime.\n")

    # Define contrarian: rev_growth < 10 AND om_slope < 0
    # Define momentum: rev_growth > 20 AND om_slope > 1
    for q in sorted(df["quarter"].unique()):
        sub = df[df["quarter"] == q].copy()
        sub_valid = sub.dropna(subset=["fwd_3m", "rev_growth", "om_slope"])

        contrarian = sub_valid[(sub_valid["rev_growth"] < 10) & (sub_valid["om_slope"] < 0)]
        momentum = sub_valid[(sub_valid["rev_growth"] > 20) & (sub_valid["om_slope"] > 1)]

        q_mean = sub_valid["fwd_3m"].mean()
        c_adj = contrarian["fwd_3m"].mean() - q_mean if len(contrarian) > 0 else None
        m_adj = momentum["fwd_3m"].mean() - q_mean if len(momentum) > 0 else None

        if c_adj is not None and m_adj is not None and len(contrarian) >= 5 and len(momentum) >= 5:
            spread = c_adj - m_adj
            t, p = stats.ttest_ind(contrarian["fwd_3m"], momentum["fwd_3m"], equal_var=False)
            lines.append(f"  {q}: Contrarian n={len(contrarian)}, adj={c_adj:+.1f}% | "
                         f"Momentum n={len(momentum)}, adj={m_adj:+.1f}% | "
                         f"Spread={spread:+.1f}% | t={t:.2f}, p={p:.3f}")
        else:
            c_str = f"n={len(contrarian)}, adj={c_adj:+.1f}%" if c_adj is not None else f"n={len(contrarian)}"
            m_str = f"n={len(momentum)}, adj={m_adj:+.1f}%" if m_adj is not None else f"n={len(momentum)}"
            lines.append(f"  {q}: Contrarian {c_str} | Momentum {m_str} | (insufficient n for test)")

    # Overall within-quarter (using adj_3m which is already market-adjusted)
    valid = df.dropna(subset=["adj_3m", "rev_growth", "om_slope"])
    contrarian_all = valid[(valid["rev_growth"] < 10) & (valid["om_slope"] < 0)]
    momentum_all = valid[(valid["rev_growth"] > 20) & (valid["om_slope"] > 1)]
    if len(contrarian_all) > 0 and len(momentum_all) > 0:
        t, p = stats.ttest_ind(contrarian_all["adj_3m"], momentum_all["adj_3m"], equal_var=False)
        lines.append(f"\n  OVERALL (market-adjusted): Contrarian adj_3m={contrarian_all['adj_3m'].mean():+.1f}% (n={len(contrarian_all)}) | "
                     f"Momentum adj_3m={momentum_all['adj_3m'].mean():+.1f}% (n={len(momentum_all)}) | "
                     f"t={t:.2f}, p={p:.3f}")
        lines.append(f"  Contrarian win rate: {(contrarian_all['adj_3m'] > 0).mean()*100:.0f}%")
        lines.append(f"  Momentum win rate: {(momentum_all['adj_3m'] > 0).mean()*100:.0f}%")

    # =========================================================================
    # TEST 2: Exclude extreme quarters (Q4'24 crash + Q4'25 euphoria)
    # =========================================================================
    lines.append(section_header("TEST 2: EXCLUDE EXTREME QUARTERS (Q4'24 + Q4'25)"))
    lines.append("Q4'24 was a tariff crash, Q4'25 was AI euphoria. Excluding both tests")
    lines.append("whether findings hold in 'normal' quarters (Q1'25, Q2'25, Q3'25).\n")

    df_mid = df[~df["quarter"].isin(["Q4'24", "Q4'25"])].copy()
    valid_mid = df_mid.dropna(subset=["adj_3m", "rev_growth", "om_slope"])

    contrarian_mid = valid_mid[(valid_mid["rev_growth"] < 10) & (valid_mid["om_slope"] < 0)]
    momentum_mid = valid_mid[(valid_mid["rev_growth"] > 20) & (valid_mid["om_slope"] > 1)]

    lines.append(f"  Observations (excl Q4'24,Q4'25): {len(valid_mid)}")
    if len(contrarian_mid) >= 5 and len(momentum_mid) >= 5:
        t, p = stats.ttest_ind(contrarian_mid["adj_3m"], momentum_mid["adj_3m"], equal_var=False)
        lines.append(f"  Contrarian: n={len(contrarian_mid)}, adj_3m={contrarian_mid['adj_3m'].mean():+.1f}%, "
                     f"median={contrarian_mid['adj_3m'].median():+.1f}%, win_rate={((contrarian_mid['adj_3m'] > 0).mean()*100):.0f}%")
        lines.append(f"  Momentum:   n={len(momentum_mid)}, adj_3m={momentum_mid['adj_3m'].mean():+.1f}%, "
                     f"median={momentum_mid['adj_3m'].median():+.1f}%, win_rate={((momentum_mid['adj_3m'] > 0).mean()*100):.0f}%")
        lines.append(f"  Spread: {contrarian_mid['adj_3m'].mean() - momentum_mid['adj_3m'].mean():+.1f}% | t={t:.2f}, p={p:.3f}")
    else:
        lines.append(f"  Contrarian: n={len(contrarian_mid)}")
        lines.append(f"  Momentum: n={len(momentum_mid)}")

    # Also test revenue growth correlation excluding extreme quarters
    r, p = stats.spearmanr(valid_mid["rev_growth"], valid_mid["adj_3m"])
    lines.append(f"\n  Revenue growth vs adj_3m (excl extremes): r={r:.3f}, p={p:.3f}")
    r2, p2 = stats.spearmanr(valid_mid.dropna(subset=["om_slope"])["om_slope"],
                              valid_mid.dropna(subset=["om_slope"])["adj_3m"])
    lines.append(f"  OM slope vs adj_3m (excl extremes): r={r2:.3f}, p={p2:.3f}")

    # =========================================================================
    # TEST 3: Sector decomposition — is it just semiconductors?
    # =========================================================================
    lines.append(section_header("TEST 3: SECTOR DECOMPOSITION"))
    lines.append("The AI boom disproportionately benefited semiconductors. Testing whether")
    lines.append("contrarian signal exists outside of semis.\n")

    valid_all = df.dropna(subset=["adj_3m", "rev_growth", "om_slope"])

    for sector in ["semi", "non-semi"]:
        if sector == "semi":
            sub = valid_all[valid_all["sector"] == "semi"]
        else:
            sub = valid_all[valid_all["sector"] != "semi"]

        contrarian_s = sub[(sub["rev_growth"] < 10) & (sub["om_slope"] < 0)]
        momentum_s = sub[(sub["rev_growth"] > 20) & (sub["om_slope"] > 1)]

        lines.append(f"  {sector.upper()} (n={len(sub)}):")
        if len(contrarian_s) >= 3 and len(momentum_s) >= 3:
            t, p = stats.ttest_ind(contrarian_s["adj_3m"], momentum_s["adj_3m"], equal_var=False)
            lines.append(f"    Contrarian: n={len(contrarian_s)}, adj_3m={contrarian_s['adj_3m'].mean():+.1f}%")
            lines.append(f"    Momentum:   n={len(momentum_s)}, adj_3m={momentum_s['adj_3m'].mean():+.1f}%")
            lines.append(f"    Spread: {contrarian_s['adj_3m'].mean() - momentum_s['adj_3m'].mean():+.1f}% | p={p:.3f}")
        else:
            lines.append(f"    Contrarian: n={len(contrarian_s)} | Momentum: n={len(momentum_s)} (insufficient)")

        # Revenue growth correlation within sector
        r, p = stats.spearmanr(sub["rev_growth"], sub["adj_3m"])
        lines.append(f"    Rev growth vs adj_3m: r={r:.3f}, p={p:.3f}")

    # Semi vs non-semi overall returns
    semi = valid_all[valid_all["sector"] == "semi"]
    non_semi = valid_all[valid_all["sector"] != "semi"]
    lines.append(f"\n  Semi avg adj_3m: {semi['adj_3m'].mean():+.1f}% (n={len(semi)})")
    lines.append(f"  Non-semi avg adj_3m: {non_semi['adj_3m'].mean():+.1f}% (n={len(non_semi)})")

    # =========================================================================
    # TEST 4: Beta adjustment
    # =========================================================================
    lines.append(section_header("TEST 4: BETA ADJUSTMENT"))
    lines.append("Beaten-down stocks tend to have higher beta, so they mechanically")
    lines.append("outperform in bull markets. Testing with beta-adjusted returns.\n")

    # Fetch betas (expensive — sample a subset)
    lines.append("  Fetching betas for unique tickers (this takes a moment)...")
    print("Fetching betas...", flush=True)

    unique_tickers = df["ticker"].unique()
    beta_cache = {}
    for i, tick in enumerate(unique_tickers):
        if i % 20 == 0:
            print(f"  Beta: {i}/{len(unique_tickers)}...", flush=True)
        # Use the most recent entry_date for this ticker
        entries = df[df["ticker"] == tick]["entry_date"].dropna()
        if len(entries) == 0:
            continue
        latest_entry = entries.iloc[-1]
        beta = fetch_spy_beta(tick, latest_entry)
        if beta is not None:
            beta_cache[tick] = beta

    df["beta"] = df["ticker"].map(beta_cache)
    lines.append(f"  Betas fetched for {len(beta_cache)}/{len(unique_tickers)} tickers")

    beta_valid = df.dropna(subset=["beta", "fwd_3m", "adj_3m"])
    if len(beta_valid) > 20:
        # Beta-adjusted return = raw return - beta * market return
        # Market return per quarter = quarter mean of fwd_3m (approximate)
        q_market = df.groupby("quarter")["fwd_3m"].mean()
        beta_valid = beta_valid.copy()
        beta_valid["mkt_ret"] = beta_valid["quarter"].map(q_market)
        beta_valid["beta_adj_3m"] = beta_valid["fwd_3m"] - beta_valid["beta"] * beta_valid["mkt_ret"]

        # Re-test contrarian vs momentum with beta-adjusted returns
        contrarian_b = beta_valid[(beta_valid["rev_growth"] < 10) & (beta_valid["om_slope"] < 0)]
        momentum_b = beta_valid[(beta_valid["rev_growth"] > 20) & (beta_valid["om_slope"] > 1)]

        lines.append(f"\n  Beta distribution: mean={beta_valid['beta'].mean():.2f}, median={beta_valid['beta'].median():.2f}")
        lines.append(f"  Contrarian avg beta: {contrarian_b['beta'].mean():.2f}" if len(contrarian_b) > 0 else "")
        lines.append(f"  Momentum avg beta: {momentum_b['beta'].mean():.2f}" if len(momentum_b) > 0 else "")

        if len(contrarian_b) >= 5 and len(momentum_b) >= 5:
            t, p = stats.ttest_ind(contrarian_b["beta_adj_3m"], momentum_b["beta_adj_3m"], equal_var=False)
            lines.append(f"\n  BETA-ADJUSTED RESULTS:")
            lines.append(f"  Contrarian: n={len(contrarian_b)}, beta_adj_3m={contrarian_b['beta_adj_3m'].mean():+.1f}%")
            lines.append(f"  Momentum:   n={len(momentum_b)}, beta_adj_3m={momentum_b['beta_adj_3m'].mean():+.1f}%")
            lines.append(f"  Spread: {contrarian_b['beta_adj_3m'].mean() - momentum_b['beta_adj_3m'].mean():+.1f}% | t={t:.2f}, p={p:.3f}")

        # Also test revenue growth correlation with beta-adjusted returns
        r, p = stats.spearmanr(beta_valid["rev_growth"], beta_valid["beta_adj_3m"])
        lines.append(f"\n  Rev growth vs beta_adj_3m: r={r:.3f}, p={p:.3f}")

    # =========================================================================
    # TEST 5: Per-quarter signal consistency
    # =========================================================================
    lines.append(section_header("TEST 5: PER-QUARTER SIGNAL CONSISTENCY"))
    lines.append("For each quarter, compute the Spearman correlation of rev_growth and")
    lines.append("om_slope vs adj_3m. A structural signal should be consistently negative.\n")

    for signal, label in [("rev_growth", "Rev Growth"), ("om_slope", "OM Slope")]:
        lines.append(f"  {label} vs adj_3m by quarter:")
        quarter_rs = []
        for q in sorted(df["quarter"].unique()):
            sub = df[df["quarter"] == q].dropna(subset=[signal, "adj_3m"])
            if len(sub) >= 15:
                r, p = stats.spearmanr(sub[signal], sub["adj_3m"])
                direction = "contrarian" if r < 0 else "momentum"
                lines.append(f"    {q}: r={r:+.3f}, p={p:.3f} ({direction}) n={len(sub)}")
                quarter_rs.append(r)
            else:
                lines.append(f"    {q}: n={len(sub)} (insufficient)")
        if quarter_rs:
            neg_count = sum(1 for r in quarter_rs if r < 0)
            lines.append(f"    Negative in {neg_count}/{len(quarter_rs)} quarters "
                         f"({'consistent' if neg_count >= len(quarter_rs)*0.6 else 'INCONSISTENT'})")
        lines.append("")

    # =========================================================================
    # TEST 6: Contrarian signal by market regime
    # =========================================================================
    lines.append(section_header("TEST 6: MARKET REGIME CLASSIFICATION"))
    lines.append("Classify quarters as BULL (mean >15%), BEAR (mean <0%), or NEUTRAL.\n")

    q_stats = df.groupby("quarter")["fwd_3m"].agg(["mean", "median", "count"])
    for q in sorted(q_stats.index):
        m = q_stats.loc[q, "mean"]
        regime = "BULL" if m > 15 else ("BEAR" if m < 0 else "NEUTRAL")
        lines.append(f"  {q}: mean={m:+.1f}%, regime={regime}")

    # Test contrarian within each regime type
    for regime_name, quarters in [("BULL", [q for q in q_stats.index if q_stats.loc[q, "mean"] > 15]),
                                   ("BEAR", [q for q in q_stats.index if q_stats.loc[q, "mean"] < 0]),
                                   ("NEUTRAL", [q for q in q_stats.index if 0 <= q_stats.loc[q, "mean"] <= 15])]:
        sub = df[df["quarter"].isin(quarters)].dropna(subset=["adj_3m", "rev_growth", "om_slope"])
        if len(sub) < 10:
            lines.append(f"\n  {regime_name}: n={len(sub)} (insufficient)")
            continue
        r, p = stats.spearmanr(sub["rev_growth"], sub["adj_3m"])
        lines.append(f"\n  {regime_name} quarters ({', '.join(quarters)}):")
        lines.append(f"    n={len(sub)}, rev_growth vs adj_3m: r={r:+.3f}, p={p:.3f}")

        contrarian_r = sub[(sub["rev_growth"] < 10) & (sub["om_slope"] < 0)]
        momentum_r = sub[(sub["rev_growth"] > 20) & (sub["om_slope"] > 1)]
        if len(contrarian_r) >= 3 and len(momentum_r) >= 3:
            lines.append(f"    Contrarian: n={len(contrarian_r)}, adj_3m={contrarian_r['adj_3m'].mean():+.1f}%")
            lines.append(f"    Momentum:   n={len(momentum_r)}, adj_3m={momentum_r['adj_3m'].mean():+.1f}%")

    # =========================================================================
    # TEST 7: Leverage collapse — per-quarter consistency
    # =========================================================================
    lines.append(section_header("TEST 7: LEVERAGE COLLAPSE — REGIME ROBUSTNESS"))
    lines.append("Test whether leverage collapse signal is consistent across quarters.\n")

    for q in sorted(df["quarter"].unique()):
        sub = df[df["quarter"] == q].dropna(subset=["adj_3m"])
        collapse = sub[sub["has_leverage_collapse"] == True]
        clean = sub[sub["has_leverage_collapse"] == False]
        if len(collapse) >= 3 and len(clean) >= 3:
            gap = clean["adj_3m"].mean() - collapse["adj_3m"].mean()
            t, p = stats.ttest_ind(clean["adj_3m"], collapse["adj_3m"], equal_var=False)
            lines.append(f"  {q}: Clean adj={clean['adj_3m'].mean():+.1f}% (n={len(clean)}) | "
                         f"Collapse adj={collapse['adj_3m'].mean():+.1f}% (n={len(collapse)}) | "
                         f"Gap={gap:+.1f}% | p={p:.3f}")

    # =========================================================================
    # TEST 8: Score delta — per-quarter consistency
    # =========================================================================
    lines.append(section_header("TEST 8: SCORE DELTA — REGIME ROBUSTNESS"))
    lines.append("Test if score increases predict outperformance within each quarter.\n")

    # Score delta: same ticker across consecutive quarters
    df_sorted = df.sort_values(["ticker", "quarter"])
    df_sorted["prev_score"] = df_sorted.groupby("ticker")["score"].shift(1)
    df_sorted["score_delta"] = df_sorted["score"] - df_sorted["prev_score"]

    for q in sorted(df_sorted["quarter"].unique()):
        sub = df_sorted[df_sorted["quarter"] == q].dropna(subset=["score_delta", "adj_3m"])
        if len(sub) >= 10:
            big_rise = sub[sub["score_delta"] > 10]
            others = sub[sub["score_delta"] <= 10]
            if len(big_rise) >= 3:
                lines.append(f"  {q}: Big rise (>+10) n={len(big_rise)}, adj_3m={big_rise['adj_3m'].mean():+.1f}% | "
                             f"Others n={len(others)}, adj_3m={others['adj_3m'].mean():+.1f}%")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    lines.append(section_header("SUMMARY & CONCLUSIONS"))
    lines.append("The tests above answer: 'Are our findings regime-specific or structural?'\n")
    lines.append("Interpretation guide:")
    lines.append("  - If contrarian signal holds WITHIN each quarter (Test 1): STRUCTURAL")
    lines.append("  - If it only holds across quarters: REGIME ARTIFACT (buy crash, sell boom)")
    lines.append("  - If beta adjustment eliminates the spread: BETA ARTIFACT (not alpha)")
    lines.append("  - If it only works in semis: SECTOR-SPECIFIC (AI boom artifact)")
    lines.append("  - If leverage collapse is consistent per-quarter: STRUCTURAL signal")
    lines.append("")

    report = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(report)
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    run_analysis()
