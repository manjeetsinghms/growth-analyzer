"""Batch backtest runner — processes tickers sequentially with hard timeouts."""
import subprocess, sys, os, time, json

TICKERS = [
    "SIMO","AMD","MU","TTMI","LQDA","SNDK","MTSI","MRVL","SANM","ARW",
    "KLIC","BTSG","MCHP","AVT","LSCC","ASX","DELL","RELY","FLYW","ADI",
    "CIEN","SM","AMKR","COHR","LFST","STM","ACMR","ESPR","KNSA","NBIX",
    "DIOD","MPWR","VIST","PDFS","NVDA","ROKU","CSTM","MRX","NEXA","SNEX",
    "AVGO","NESR","WBI","CRDO","B","PAAS","RERE","STRL","STX","ARM",
    "ALAB","WDC","RSI","AAON","PWR","COCO","SEZL","GLW","AMSC","NVT",
    "MTZ","VG","KEYS","GOOGL","SEI","GOOG","CGNX","NUE","SUN","LITE",
    "CAT","MXL","AMBQ","AIP","OSCR","BRCC","WEST","SEDG","XMTR","AMN",
    "VIAV","TE","PTRN","CERS","LINC","PLUG","KOS","CMBT","COHU","CRGY",
    "STAA","FN","CHRD","SRTA","AMBA","FSLR","ALGM","S","SVCO","TTWO",
    "SU","VNET","WELL","TOI","TRMD","LASR","CVI","SVM","TECK","CRON",
    "ERO","CDNA","CWAN","RNST","BVN","BUSE","TNK","SCZM","EXK"
]

TIMEOUT = 90
script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_fundamentals.py")
out_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def already_done(ticker):
    bt_dir = os.path.join(out_base, ticker, "backtest")
    if not os.path.isdir(bt_dir):
        # Also check for a current summary (non-backtest)
        cur_dir = os.path.join(out_base, ticker)
        if os.path.isdir(cur_dir):
            for f in os.listdir(cur_dir):
                if f.endswith(".txt") and "summary" in f:
                    return True
        return False
    for f in os.listdir(bt_dir):
        if f.endswith(".txt") and "summary" in f:
            return True
    return False


def run_with_timeout(cmd, timeout):
    """Run a command with a hard timeout, killing on Windows properly."""
    try:
        kwargs = dict(
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace"
        )
        if os.name == 'nt':
            kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(cmd, **kwargs)
        try:
            output, _ = proc.communicate(timeout=timeout)
            return output, proc.returncode
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True)
            else:
                proc.kill()
            proc.wait()
            return None, -1  # timeout
    except Exception as e:
        return str(e), -2


results_log = []
skipped = 0

for i, ticker in enumerate(TICKERS):
    if already_done(ticker):
        skipped += 1
        print(f"[{i+1}/{len(TICKERS)}] {ticker} -- already done, skipping", flush=True)
        results_log.append({"ticker": ticker, "mode": "already_done", "score_line": "", "time": 0})
        continue

    print(f"\n[{i+1}/{len(TICKERS)}] Processing {ticker}...", flush=True)
    t0 = time.time()

    attempts = [
        ("backtest-6", [sys.executable, script, ticker, "--backtest", "6"]),
        ("backtest-2", [sys.executable, script, ticker, "--backtest", "2"]),
        ("plain", [sys.executable, script, ticker]),
    ]

    success = False
    for mode, cmd in attempts:
        output, rc = run_with_timeout(cmd, TIMEOUT)

        if output is None:
            print(f"  -> TIMEOUT ({mode})", flush=True)
            continue

        if rc != 0 or "SKIPPED" in (output or ""):
            if "not enough quarters" in (output or "").lower() or "need at least" in (output or "").lower():
                continue
            if "No quarterly" in (output or "") or "SKIPPED" in (output or ""):
                if mode == "plain":
                    elapsed = time.time() - t0
                    results_log.append({"ticker": ticker, "mode": "FAILED", "score_line": "No SEC data", "time": round(elapsed, 1)})
                    print(f"  -> FAILED (no SEC data) | {elapsed:.1f}s", flush=True)
                    success = True
                    break
                continue
            continue

        elapsed = time.time() - t0
        score_line = ""
        for line in (output or "").split("\n"):
            if "Score:" in line:
                score_line = line.strip()

        results_log.append({"ticker": ticker, "mode": mode, "score_line": score_line, "time": round(elapsed, 1)})
        print(f"  -> {mode} | {score_line} | {elapsed:.1f}s", flush=True)
        success = True
        break

    if not success:
        elapsed = time.time() - t0
        results_log.append({"ticker": ticker, "mode": "FAILED", "score_line": "all attempts failed", "time": round(elapsed, 1)})
        print(f"  -> FAILED (all attempts) | {elapsed:.1f}s", flush=True)

    time.sleep(0.3)

log_path = os.path.join(out_base, "batch_results.json")
with open(log_path, "w") as f:
    json.dump(results_log, f, indent=2)

ok = [r for r in results_log if r["mode"] not in ("FAILED",)]
fail = [r for r in results_log if r["mode"] == "FAILED"]
print(f"\n\nBatch complete. {len(results_log)} tickers processed.")
print(f"Success: {len(ok)} (including {skipped} already done) | Failed: {len(fail)}")
if fail:
    print("Failed tickers:", ", ".join(r["ticker"] for r in fail))
