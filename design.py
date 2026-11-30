"""
IsoFLOP experiment designer

Design:
  * `budgets`      : compute budgets C in FLOPs (4, spanning 3 orders)
  * `n_sizes`      : model sizes per budget, geometric around Chinchilla-opt
  * `spread_levels`: corpora of differing evolutionary spread per (C, N)
  * `seeds`        : replicate seeds

At each (C, N): D = C / flops_per_token(N),
so every run in a budget costs the same FLOPs by construction
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from dataclasses import dataclass, asdict

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flops import flops_per_token, param_counts, shape_for_target_params

HUMAN_GENOME_TOKENS = 3.1e9 # hg38 non-N, single strand
MULTIZ_CORE_TOKENS = 0.227 * HUMAN_GENOME_TOKENS # ~0.70e9, multiz100way

@dataclass
class Run:
    budget_flops: float
    size_index: int
    n_layer: int
    n_head: int
    n_embd: int
    n_non_embedding: int
    n_total: int
    block_size: int
    tokens: int
    flops_per_token: float
    tokens_per_param: float
    frac_attention_flops: float
    spread: str
    seed: int

    @property
    def run_id(self) -> str:
        return (
            f"C{self.budget_flops:.0e}".replace("+", "")
            + f"_N{self.n_non_embedding/1e6:.1f}M"
            + f"_{self.spread}_s{self.seed}"
        )

def chinchilla_optimal_n(budget: float, tokens_per_param: float = 20.0) -> float:
    """N such that C = 6*N*D with D = tokens_per_param * N."""
    return (budget / (6.0 * tokens_per_param)) ** 0.5

LR_COEF = 4.57e-2       # log(LR_opt) = log(LR_COEF) + LR_EXP * log(N_non_embed)
LR_EXP = -0.253         # max |log-residual| across the 4 anchors = 0.057

def lr_for(n_non_embedding: float) -> float:
    """Frozen peak learning rate for a model of N non-embedding parameters"""
    return LR_COEF * float(n_non_embedding) ** LR_EXP

def build_grid(
    budgets: list[float],
    *,
    block_size: int = 1024,
    vocab_size: int = 8,
    n_sizes: int = 5,
    size_span: float = 4.0,
    spread_levels: tuple[str, ...] = ("narrow", "medium", "broad"),
    seeds: tuple[int, ...] = (0,),
    tokens_per_param: float = 20.0,
    aspect_ratio: int = 64,
) -> list[Run]:
    """Enumerate every run -- `size_span` = ratio of largest to Chinchilla-opt"""
    runs: list[Run] = []
    # geometric multipliers centred on 1.0, e.g. 5 sizes over [1/4, 4]
    lo = 1.0 / size_span
    if n_sizes == 1:
        mults = [1.0]
    else:
        mults = [lo * (size_span**2) ** (i / (n_sizes - 1)) for i in range(n_sizes)]

    for budget in budgets:
        n_opt = chinchilla_optimal_n(budget, tokens_per_param)
        for si, m in enumerate(mults):
            shape = shape_for_target_params(
                n_opt * m, aspect_ratio=aspect_ratio
            )
            pc = param_counts(
                shape.n_layer, shape.n_embd, vocab_size, block_size
            )
            fpt = flops_per_token(
                shape.n_layer, shape.n_head, shape.n_embd,
                block_size, vocab_size,
            )
            tokens = int(budget / fpt["total"])
            for spread, seed in itertools.product(spread_levels, seeds):
                runs.append(
                    Run(
                        budget_flops=budget,
                        size_index=si,
                        n_layer=shape.n_layer,
                        n_head=shape.n_head,
                        n_embd=shape.n_embd,
                        n_non_embedding=pc["n_non_embedding"],
                        n_total=pc["n_total"],
                        block_size=block_size,
                        tokens=tokens,
                        flops_per_token=fpt["total"],
                        tokens_per_param=tokens / pc["n_non_embedding"],
                        frac_attention_flops=fpt["frac_attention"],
                        spread=spread,
                        seed=seed,
                    )
                )
    return runs

def data_constraint_crossover(
    block_size: int = 1024,
    vocab_size: int = 8,
    tokens_per_param: float = 20.0,
    unique_tokens: float = MULTIZ_CORE_TOKENS,
    aspect_ratio: int = 64,
) -> dict:
    """
    Compute budget at which Chinchilla-optimal D exceeds the orthologous core
    """
    n_star = unique_tokens / tokens_per_param
    shape = shape_for_target_params(n_star, aspect_ratio=aspect_ratio)
    fpt = flops_per_token(
        shape.n_layer, shape.n_head, shape.n_embd, block_size, vocab_size
    )["total"]
    return {
        "unique_tokens": unique_tokens,
        "n_at_crossover": n_star,
        "shape_at_crossover": str(shape),
        "crossover_flops": fpt * unique_tokens,
    }

def write_grid(runs: list[Run], path: str) -> None:
    with open(path, "w") as fh:
        for r in runs:
            fh.write(json.dumps({"run_id": r.run_id, **asdict(r)}) + "\n")

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--budgets", nargs="*", type=float,
                   default=[1e16, 1e17, 1e18])
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--seeds", nargs="*", type=int, default=[0])
    p.add_argument("--out", default="runs/grid.jsonl")
    a = p.parse_args()
    runs = build_grid(a.budgets, block_size=a.block_size, seeds=tuple(a.seeds))
    write_grid(runs, a.out)
    print(json.dumps(data_constraint_crossover(a.block_size), indent=2))
