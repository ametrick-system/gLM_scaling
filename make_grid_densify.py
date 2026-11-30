#!/usr/bin/env python
"""Append densification runs to runs/grid_rigorous.jsonl, in priority order.

Batches (each contiguous, so each is one --array range):
  B  1e16 @ 0.39M   x3 spreads x3 seeds  -- may finally BRACKET 1e16 (2.34 epochs)
  C  1e18 @ 16.87M  x3 spreads x1 seed   -- balances broad's left arm, widens the fan-out
  D  1e18 @ 10.62M  x3 spreads x1 seed   -- completes broad's balance (vertex 41.6M)
  E  1e17 @ 0.39M   x3 spreads x3 seeds  -- optional: 1e17's left arm (23.4 epochs)

Appends only; existing indices are untouched. size_index is never 2, so the
--save-ckpt branch never fires.
"""
import json, os, flops

GRID = "runs/grid_rigorous.jsonl"
BATCHES = [
    ("B  1e16 @ 0.39M", 1e16, 128, (0, 1, 2), 0),
    ("C  1e18 @ 16.87M", 1e18, 448, (0,), 11),
    ("D  1e18 @ 10.62M", 1e18, 384, (0,), 8),
    ("E  1e17 @ 0.39M", 1e17, 128, (0, 1, 2), 0),
]

existing = [l for l in open(GRID).read().splitlines() if l.strip()]
have = {json.loads(l)["run_id"] for l in existing}
start = len(existing)
out, report = [], []

for label, C, d, seeds, si in BATCHES:
    L = d // 64
    pc = flops.param_counts(L, d, 8, 1024)
    ft = flops.flops_per_token(L, L, d, 1024, 8)
    N, fpt = pc["n_non_embedding"], ft["total"]
    tok = int(C / fpt)
    first = start + len(out)
    for seed in seeds:
        for spread in ("narrow", "medium", "broad"):
            rid = f"C{C:.0e}_N{N/1e6:.1f}M_{spread}_s{seed}".replace("+", "")
            assert rid not in have, f"duplicate run_id {rid}"
            assert si != 2
            out.append(json.dumps({
                "run_id": rid, "budget_flops": C, "size_index": si,
                "n_layer": L, "n_head": L, "n_embd": d,
                "n_non_embedding": N, "n_total": pc["n_total"], "block_size": 1024,
                "tokens": tok, "flops_per_token": fpt, "tokens_per_param": tok / N,
                "frac_attention_flops": ft["frac_attention"], "spread": spread, "seed": seed,
            }))
    report.append((label, first, start + len(out) - 1, N, tok, tok // 262144, tok / 0.769e9))

with open(GRID, "a") as fh:
    fh.write("\n".join(out) + "\n")

print(f"appended {len(out)} lines to {GRID} (now {start + len(out)} total)\n")
print(f"{'batch':18} {'--array':>12} {'N':>10} {'tokens':>15} {'steps':>8} {'epochs':>7}")
for lab, a, b, N, tok, stp, ep in report:
    print(f"{lab:18} {f'{a}-{b}':>12} {N/1e6:9.2f}M {tok:15,} {stp:8,} {ep:7.2f}")
