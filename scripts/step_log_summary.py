#!/usr/bin/env python3
"""Summarise a CMOD_STEP_LOG CSV written by the Qwen4 NVMe-MoE CUDA engine.

Usage: python3 scripts/step_log_summary.py <step_log.csv> [--since SECONDS]

Prints:
  1. per step kind: count, rows, context, and p50/p95 of flight_ms and cycle_ms;
  2. the cycle of steps that carry decode rows (what a decoding user waits per token step),
     split by whether a prompt chunk ran in the same window;
  3. a least-squares fit flight_ms ~ a + b*pre_rows + c*pre_attn_k over steps with prompt rows,
     the cost model for budgeting prompt chunks by time instead of by rows.
"""
import csv
import sys

# A cycle longer than this since the group's previous completion, with that much host time,
# means the group sat idle (no work) rather than waiting on the GPUs.
IDLE_HOST_MS = 50.0


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def fnum(v):
    return float(v) if v not in ("", None) else None


def load(path, since):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["t_s"] == "t_s":  # header repeated after a restart (file is appended)
                continue
            d = {k: r[k] for k in r}
            for k in ("t_s", "enqueue_ms", "wait_ms", "flight_ms"):
                d[k] = float(r[k])
            for k in ("host_ms", "cycle_ms"):
                d[k] = fnum(r[k])
            for k in ("group", "dec_rows", "pre_rows", "dec_seqs", "pre_seqs", "ctx_max", "dec_attn_k", "pre_attn_k", "split"):
                d[k] = int(r[k])
            rows.append(d)
    # t_s restarts at 0 on every server start: keep the last run only.
    last = 0
    for i in range(1, len(rows)):
        if rows[i]["t_s"] < rows[i - 1]["t_s"]:
            last = i
    rows = rows[last:]
    if since:
        end = rows[-1]["t_s"] if rows else 0
        rows = [r for r in rows if r["t_s"] >= end - since]
    return rows


def busy_cycle(r):
    return r["cycle_ms"] is not None and (r["host_ms"] is None or r["host_ms"] < IDLE_HOST_MS)


def lstsq(xs, ys):
    """Least squares through the normal equations, Gaussian elimination."""
    n = len(xs[0])
    m = [[sum(x[i] * x[j] for x in xs) for j in range(n)] + [sum(x[i] * y for x, y in zip(xs, ys))] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-9 * max(1.0, abs(m[c][c])):
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    since = None
    if "--since" in args:
        i = args.index("--since")
        since = float(args[i + 1])
        del args[i : i + 2]
    rows = load(args[0], since)
    if not rows:
        print("no steps in log")
        return
    span = rows[-1]["t_s"] - rows[0]["t_s"]
    print(f"{len(rows)} steps over {span:.0f} s\n")

    print("1. per kind")
    print(f"   {'kind':<11}{'n':>7}{'dec':>6}{'pre':>6}{'ctx_max':>9}   flight p50/p95 ms   cycle p50/p95 ms")
    for kind in ("decode", "il_decode", "mixed", "il_prefill", "prefill"):
        s = [r for r in rows if r["kind"] == kind]
        if not s:
            continue
        fl = [r["flight_ms"] for r in s]
        cy = [r["cycle_ms"] for r in s if busy_cycle(r)]
        avg = lambda k: sum(r[k] for r in s) / len(s)
        print(
            f"   {kind:<11}{len(s):>7}{avg('dec_rows'):>6.1f}{avg('pre_rows'):>6.0f}{avg('ctx_max'):>9.0f}"
            f"   {pct(fl, 50):>7.1f} / {pct(fl, 95):<7.1f}   {pct(cy, 50):>7.1f} / {pct(cy, 95):<7.1f}"
        )

    print("\n2. steps carrying decode rows: cycle_ms (the per-step wait a decoding user sees)")
    pre_done = [(r["t_s"], r) for r in rows if r["pre_rows"] > 0]
    clean, with_pre, with_long = [], [], []
    j = 0
    for r in rows:
        if r["dec_rows"] == 0 or not busy_cycle(r):
            continue
        t1, t0 = r["t_s"], r["t_s"] - r["cycle_ms"] / 1e3
        # prompt chunks that completed inside this step's cycle window
        while j < len(pre_done) and pre_done[j][0] <= t0:
            j += 1
        k, inside = j, []
        while k < len(pre_done) and pre_done[k][0] <= t1:
            inside.append(pre_done[k][1])
            k += 1
        if not inside:
            clean.append(r["cycle_ms"])
        else:
            with_pre.append(r["cycle_ms"])
            if max(x["ctx_max"] for x in inside) >= 32768:
                with_long.append(r["cycle_ms"])
    for name, xs in (("no prompt chunk", clean), ("prompt chunk in window", with_pre), ("  ...at ctx >= 32K", with_long)):
        if xs:
            print(f"   {name:<24} n={len(xs):>6}  p50={pct(xs, 50):6.1f}  p90={pct(xs, 90):6.1f}  p99={pct(xs, 99):6.1f}  max={max(xs):7.1f}")

    print("\n3. cost model over steps with prompt rows: flight_ms ~ a + b*pre_rows + c*pre_attn_k")
    s = [r for r in rows if r["pre_rows"] > 0]
    if len(s) < 10:
        print("   too few prompt steps")
        return
    rows_vary = len({r["pre_rows"] for r in s}) > 1
    # With one chunk size only, rows cannot be told apart from the constant: fit a + c*attn.
    cols = (lambda r: (1.0, r["pre_rows"], r["pre_attn_k"])) if rows_vary else (lambda r: (1.0, r["pre_attn_k"]))
    xs = [cols(r) for r in s]
    ys = [r["flight_ms"] for r in s]
    coef = lstsq(xs, ys)
    if not coef:
        print("   singular fit (not enough variety in contexts)")
        return
    a, b, c = coef if rows_vary else (coef[0], 0.0, coef[1])
    mean = sum(ys) / len(ys)
    ss_tot = sum((y - mean) ** 2 for y in ys)
    ss_res = sum((y - (a + b * r["pre_rows"] + c * r["pre_attn_k"])) ** 2 for r, y in zip(s, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    note = "" if rows_vary else "  (one chunk size only: b folded into a)"
    print(f"   a={a:.2f} ms  b={b * 1000:.1f} us/row  c={c * 1000:.2f} us per 1K attended cells   R^2={r2:.2f}  (n={len(s)}){note}")
    print("   predicted ms for one prompt chunk:")
    print(f"   {'ctx':>8}" + "".join(f"{n:>9}" for n in (8, 64, 256, 512)))
    for ctx in (2048, 16384, 65536, 131072):
        line = f"   {ctx:>8}"
        for n in (8, 64, 256, 512):
            attn_k = n * ctx / 1000  # each row attends to ~ctx cells
            line += f"{a + b * n + c * attn_k:>9.1f}"
        print(line)


if __name__ == "__main__":
    main()
