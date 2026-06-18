"""Combine fundamental signal ranking with valuation metrics."""
import pandas as pd
import numpy as np

val = {
    'COCO':  {'pe_f': 38.1, 'ps': 6.8, 'ev_eb': 43.3, 'peg': None, 'pct_52h': -2,  'fund_rank': 11.0},
    'AMN':   {'pe_f': 24.7, 'ps': 0.3, 'ev_eb': 4.3,  'peg': 1.22, 'pct_52h': -15, 'fund_rank': 9.5},
    'GLW':   {'pe_f': 42.8, 'ps': 9.5, 'ev_eb': 42.0, 'peg': 1.41, 'pct_52h': -15, 'fund_rank': 9.5},
    'WDC':   {'pe_f': 26.4, 'ps': 13.5,'ev_eb': 39.9, 'peg': 0.41, 'pct_52h': -12, 'fund_rank': 9.5},
    'CSTM':  {'pe_f': 11.0, 'ps': 0.5, 'ev_eb': 6.6,  'peg': 0.40, 'pct_52h': -8,  'fund_rank': 9.0},
    'STRL':  {'pe_f': 33.6, 'ps': 8.0, 'ev_eb': 39.5, 'peg': 3.24, 'pct_52h': -16, 'fund_rank': 9.0},
    'STX':   {'pe_f': 28.7, 'ps': 15.3,'ev_eb': 48.8, 'peg': 0.51, 'pct_52h': -11, 'fund_rank': 9.0},
    'ARW':   {'pe_f': 10.1, 'ps': 0.3, 'ev_eb': 10.3, 'peg': 0.95, 'pct_52h': -1,  'fund_rank': 9.0},
    'BRCC':  {'pe_f': 58.3, 'ps': 0.5, 'ev_eb': None, 'peg': None, 'pct_52h': -17, 'fund_rank': 9.0},
    'PWR':   {'pe_f': 43.2, 'ps': 3.5, 'ev_eb': 42.3, 'peg': 1.94, 'pct_52h': -10, 'fund_rank': 9.0},
    'NUE':   {'pe_f': 14.3, 'ps': 1.5, 'ev_eb': 11.5, 'peg': 5.21, 'pct_52h': -4,  'fund_rank': 9.0},
    'FN':    {'pe_f': 38.3, 'ps': 5.6, 'ev_eb': 47.5, 'peg': None, 'pct_52h': -12, 'fund_rank': 9.0},
    'PDFS':  {'pe_f': 28.7, 'ps': 8.1, 'ev_eb': 62.1, 'peg': 4.19, 'pct_52h': -21, 'fund_rank': 9.0},
    'ALGM':  {'pe_f': 30.1, 'ps': 9.2, 'ev_eb': 67.9, 'peg': None, 'pct_52h': -14, 'fund_rank': 9.0},
    'SUN':   {'pe_f': 22.9, 'ps': 0.4, 'ev_eb': 10.9, 'peg': 8.54, 'pct_52h': -1,  'fund_rank': 8.5},
    'MCHP':  {'pe_f': 23.0, 'ps': 10.8,'ev_eb': 45.3, 'peg': 0.34, 'pct_52h': -11, 'fund_rank': 8.5},
    'CIEN':  {'pe_f': 63.5, 'ps': 15.3,'ev_eb': 138.0,'peg': 2.26, 'pct_52h': -7,  'fund_rank': 8.5},
    'FSLR':  {'pe_f': 10.2, 'ps': 4.7, 'ev_eb': 10.4, 'peg': 0.62, 'pct_52h': -17, 'fund_rank': 8.5},
    'AMD':   {'pe_f': 34.6, 'ps': 19.5,'ev_eb': 97.1, 'peg': 1.01, 'pct_52h': -5,  'fund_rank': 8.0},
    'RSI':   {'pe_f': 32.9, 'ps': 5.2, 'ev_eb': 17.2, 'peg': None, 'pct_52h': -5,  'fund_rank': 8.0},
}

vdf = pd.DataFrame.from_dict(val, orient='index')
vdf.index.name = 'ticker'
vdf = vdf.reset_index()

# --- Valuation scoring ---

def score_pe(pe):
    if pd.isna(pe) or pe is None: return 0
    if pe < 15: return 3.0
    if pe < 25: return 2.0
    if pe < 35: return 1.0
    if pe < 50: return 0.0
    return -1.0

def score_ps(ps):
    if pd.isna(ps) or ps is None: return 0
    if ps < 1: return 3.0
    if ps < 3: return 2.0
    if ps < 6: return 1.0
    if ps < 10: return 0.0
    return -1.0

def score_ev(ev):
    if pd.isna(ev) or ev is None or ev < 0: return 0
    if ev < 10: return 3.0
    if ev < 20: return 2.0
    if ev < 40: return 1.0
    if ev < 60: return 0.0
    return -1.0

def score_peg(peg):
    if pd.isna(peg) or peg is None: return 0
    if peg < 0.5: return 2.0
    if peg < 1.0: return 1.5
    if peg < 1.5: return 1.0
    if peg < 2.5: return 0.0
    return -1.0

def score_drawdown(poh):
    if pd.isna(poh) or poh is None: return 0
    if poh < -20: return 2.0
    if poh < -15: return 1.5
    if poh < -10: return 1.0
    if poh < -5: return 0.5
    return 0.0

vdf['pe_score'] = vdf['pe_f'].apply(score_pe)
vdf['ps_score'] = vdf['ps'].apply(score_ps)
vdf['ev_score'] = vdf['ev_eb'].apply(score_ev)
vdf['peg_score'] = vdf['peg'].apply(score_peg)
vdf['drawdown_score'] = vdf['pct_52h'].apply(score_drawdown)

vdf['val_score'] = vdf['pe_score'] + vdf['ps_score'] + vdf['ev_score'] + vdf['peg_score'] + vdf['drawdown_score']

# COMBINED: 60% fundamental + 40% valuation
vdf['combined'] = (vdf['fund_rank'] * 0.6) + (vdf['val_score'] * 0.4)

vdf_sorted = vdf.sort_values('combined', ascending=False)

print(f"{'Rk':<3} {'Ticker':<7} {'FundPts':>8} {'ValPts':>7} {'Combined':>9} "
      f"{'P/E(F)':>7} {'P/S':>5} {'EV/EB':>6} {'PEG':>5} {'%52H':>5}  {'Verdict'}")
print("=" * 105)

for i, (_, r) in enumerate(vdf_sorted.iterrows(), 1):
    pe_s = f"{r['pe_f']:.0f}" if pd.notna(r['pe_f']) else "n/a"
    ps_s = f"{r['ps']:.1f}" if pd.notna(r['ps']) else "n/a"
    ev_s = f"{r['ev_eb']:.0f}" if pd.notna(r['ev_eb']) and r['ev_eb'] and r['ev_eb'] > 0 else "n/a"
    pg_s = f"{r['peg']:.1f}" if pd.notna(r['peg']) else "n/a"
    ph_s = f"{r['pct_52h']:.0f}%"

    fund = r['fund_rank']
    v = r['val_score']
    if fund >= 9 and v >= 8:
        verdict = "STRONG BUY: cheap + strong fundamentals"
    elif fund >= 9 and v >= 5:
        verdict = "BUY: strong fundamentals + reasonable price"
    elif fund >= 8 and v >= 8:
        verdict = "BUY: good fundamentals + cheap"
    elif fund >= 8 and v >= 5:
        verdict = "LEAN BUY: good fundamentals + fair price"
    elif fund >= 9 and v < 5:
        verdict = "HOLD: strong but expensive"
    elif fund >= 8 and v < 3:
        verdict = "PASS: good fundamentals but overpriced"
    elif v >= 8:
        verdict = "VALUE: cheap but weaker fundamentals"
    else:
        verdict = "NEUTRAL"

    print(f"{i:<3} {r['ticker']:<7} {r['fund_rank']:>8.1f} {r['val_score']:>7.1f} {r['combined']:>9.1f} "
          f"{pe_s:>7} {ps_s:>5} {ev_s:>6} {pg_s:>5} {ph_s:>5}  {verdict}")
