#!/usr/bin/env python
"""Fit isoFLOP parabolas and the compute-optimal N_opt(C) law per phylo spread.

Reads every <run-root>/*/final.json (skips truncated runs), groups by
(budget, spread), fits val_bits_per_nt vs log10(N) to a parabola per group, and
takes the vertex as the compute-optimal size N_opt(C). Then fits
log10(N_opt) = a*log10(C) + b across budgets -> exponent a per spread
(N_opt ~ C^a), the headline compute-optimal scaling result.

Robust to PARTIAL sweeps: a (budget,spread) group with <3 distinct sizes, or a
non-convex fit, is reported but not used; the law is fit per spread over
whatever budgets yielded a vertex (needs >=2). Seeds are averaged, and their
spread is reported as the run-to-run noise.

    python fit.py --run-root runs/sweep --plot --out-dir fit_out
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np


def load_runs(root):
    rows = []
    for fj in glob.glob(os.path.join(root, "*", "final.json")):
        try:
            d = json.load(open(fj))
        except Exception as e:
            print(f"  !! skip unreadable {fj}: {e}"); continue
        if d.get("truncated"):            # final_TRUNCATED.json is a different name,
            continue                      # but guard anyway
        need = ("budget_flops", "n_non_embedding", "spread", "val_bits_per_nt")
        if all(k in d for k in need):
            rows.append(d)
    return rows


def aggregate(rows):
    """(budget,spread) -> sorted [(N, mean_bits, std_bits, n_seed), ...]."""
    bucket = defaultdict(list)
    for d in rows:
        key = (float(d["budget_flops"]), d["spread"], int(d["n_non_embedding"]))
        bucket[key].append(float(d["val_bits_per_nt"]))
    pts = defaultdict(list)
    for (C, sp, N), bits in bucket.items():
        a = np.array(bits)
        pts[(C, sp)].append((N, a.mean(), a.std(ddof=0) if len(a) > 1 else 0.0, len(a)))
    for k in pts:
        pts[k].sort()
    return pts


def fit_parabola(N, bits):
    """Return (N_opt, min_bits, coeffs, bracketed) or None if non-convex."""
    x = np.log10(np.asarray(N, float))
    a, b, c = np.polyfit(x, bits, 2)
    if a <= 0:                                   # concave -> no interior minimum
        return None
    xv = -b / (2 * a)
    bracketed = (x.min() <= xv <= x.max()) and (0 < int(np.argmin(bits)) < len(bits) - 1)
    return 10 ** xv, a * xv * xv + b * xv + c, (a, b, c), bracketed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", default="runs/sweep")
    p.add_argument("--out-dir", default="fit_out")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = load_runs(a.run_root)
    print(f"loaded {len(rows)} completed runs from {a.run_root}\n")
    pts = aggregate(rows)

    spreads = sorted({sp for (_, sp) in pts})
    budgets = sorted({C for (C, _) in pts})

    # --- per-(budget,spread) parabola -> N_opt --------------------------------
    nopt = defaultdict(dict)   # spread -> {C: N_opt}
    print(f"{'budget':>8} {'spread':>7} {'#N':>3} {'seeds':>5} "
          f"{'N_opt':>9} {'min_bits':>9} {'bracket':>7}  sizes(M):bits")
    for C in budgets:
        for sp in spreads:
            row = pts.get((C, sp))
            if not row:
                continue
            N = [r[0] for r in row]; bits = [r[1] for r in row]
            nseed = max(r[3] for r in row)
            detail = " ".join(f"{n/1e6:.1f}:{b:.4f}" for n, b in zip(N, bits))
            if len(N) >= 3:
                fit = fit_parabola(N, bits)
                if fit:
                    No, mb, _, br = fit
                    if br:                       # interior vertex: a real measurement
                        nopt[sp][C] = No
                        tag = ""
                    else:                        # vertex off the sampled range:
                        tag = "  <- EDGE, excluded (extend ladder past the min)"
                    print(f"{C:8.0e} {sp:>7} {len(N):3d} {nseed:5d} "
                          f"{No/1e6:8.2f}M {mb:9.4f} {str(br):>7}  {detail}{tag}")
                else:
                    print(f"{C:8.0e} {sp:>7} {len(N):3d} {nseed:5d} "
                          f"{'non-conv':>9} {'':9} {'':>7}  {detail}")
            else:
                print(f"{C:8.0e} {sp:>7} {len(N):3d} {nseed:5d} "
                      f"{'<3 sizes':>9} {'':9} {'':>7}  {detail}")

    # --- N_opt(C) power law per spread ---------------------------------------
    print(f"\n{'spread':>7}  N_opt ~ C^a   (budgets used)")
    law = {}
    for sp in spreads:
        d = nopt[sp]
        if len(d) >= 2:
            Cs = np.array(sorted(d)); Ns = np.array([d[C] for C in Cs])
            aexp, bexp = np.polyfit(np.log10(Cs), np.log10(Ns), 1)
            law[sp] = (aexp, bexp)
            used = ",".join(f"{C:.0e}" for C in Cs)
            print(f"{sp:>7}  a = {aexp:+.3f}        ({used})")
        else:
            print(f"{sp:>7}  (only {len(d)} budget with a vertex - need >=2)")

    # --- CSV out -------------------------------------------------------------
    with open(os.path.join(a.out_dir, "n_opt.csv"), "w") as f:
        f.write("budget_flops,spread,n_opt,used_in_law\n")
        for sp in spreads:
            for C in sorted(nopt[sp]):
                f.write(f"{C:.3e},{sp},{nopt[sp][C]:.6e},{sp in law}\n")
    with open(os.path.join(a.out_dir, "law.csv"), "w") as f:
        f.write("spread,exponent_a,intercept_b\n")
        for sp, (ae, be) in law.items():
            f.write(f"{sp},{ae:.6f},{be:.6f}\n")
    print(f"\nwrote {a.out_dir}/n_opt.csv and {a.out_dir}/law.csv")

    if a.plot:
        make_plots(pts, nopt, law, budgets, spreads, a.out_dir)
        ud = {}
        for sp in spreads:
            v = [d['unique_tokens_U_D'] for d in rows
                 if d.get('spread') == sp and 'unique_tokens_U_D' in d]
            if v:
                ud[sp] = float(np.median(v))
        make_allocation_plot(nopt, spreads, a.out_dir, ud)


def _nice_ticks(lo_M, hi_M):
    """~4-6 round tick values (in M params) spanning [lo,hi], for a log axis."""
    cand = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
    t = [c for c in cand if lo_M * 0.96 <= c <= hi_M * 1.04]
    return t or [round(lo_M, 1), round(hi_M, 1)]


def make_plots(pts, nopt, law, budgets, spreads, out_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, NullFormatter
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "legend.fontsize": 8})
    col = {"narrow": "#1f5fa8", "medium": "#e08214", "broad": "#6a3d9a"}
    lab = {"narrow": "narrow (0.026)", "medium": "medium (0.073)", "broad": "broad (0.250)"}

    def clean_logx(ax, lo_M, hi_M):
        ax.set_xscale("log")
        t = _nice_ticks(lo_M, hi_M)
        ax.xaxis.set_major_locator(FixedLocator(t))
        ax.xaxis.set_major_formatter(FixedFormatter([str(int(v)) if v >= 1 else str(v) for v in t]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())

    # ---- isoFLOP panels -----------------------------------------------------
    nb = len(budgets)
    fig, axes = plt.subplots(1, nb, figsize=(3.6 * nb, 3.6), squeeze=False)
    for ax, C in zip(axes[0], budgets):
        allN = []
        for sp in spreads:
            row = pts.get((C, sp))
            if not row:
                continue
            N = np.array([r[0] for r in row]); bits = np.array([r[1] for r in row])
            allN += list(N)
            ax.plot(N / 1e6, bits, "o", color=col.get(sp, "k"), ms=5,
                    mec="white", mew=0.6, label=lab.get(sp, sp), zorder=5)
            if len(N) >= 3:
                fit = fit_parabola(N, bits)
                if fit:
                    xx = np.linspace(np.log10(N.min()), np.log10(N.max()), 100)
                    a_, b_, c_ = fit[2]
                    ax.plot(10 ** xx / 1e6, a_ * xx ** 2 + b_ * xx + c_,
                            "-", color=col.get(sp, "k"), lw=1.5, zorder=3)
        if allN:
            clean_logx(ax, min(allN) / 1e6, max(allN) / 1e6)
        exp = int(np.log10(C))
        ax.set_title(f"$C = 10^{{{exp}}}$ FLOPs")
        ax.set_xlabel("non-embedding params $N$  (millions)")
        ax.margins(x=0.08, y=0.10)
    axes[0][0].set_ylabel("validation loss  (bits/nt)")
    axes[0][0].legend(frameon=False, title="spread (novelty)", title_fontsize=8,
                      loc="best", handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "isoflop_panels.png"), bbox_inches="tight")

    # ---- N_opt(C) -----------------------------------------------------------
    if law:
        fig2, ax2 = plt.subplots(figsize=(4.6, 3.8))
        allC = []
        for sp in spreads:
            d = nopt[sp]
            if not d:
                continue
            Cs = np.array(sorted(d)); Ns = np.array([d[C] for C in Cs]); allC += list(Cs)
            ax2.plot(Cs, Ns / 1e6, "o", color=col.get(sp, "k"), ms=7,
                     mec="white", mew=0.6, zorder=5)
            if sp in law:
                ae, be = law[sp]
                xx = np.logspace(np.log10(min(Cs)), np.log10(max(Cs)), 50)
                ax2.plot(xx, 10 ** (ae * np.log10(xx) + be) / 1e6, "-",
                         color=col.get(sp, "k"), lw=1.6,
                         label=f"{lab.get(sp, sp)}:  $N_{{opt}}\\propto C^{{{ae:+.2f}}}$")
        # Chinchilla sqrt(C/120) reference
        if allC:
            xx = np.logspace(np.log10(min(allC)), np.log10(max(allC)), 50)
            ax2.plot(xx, (xx / 120) ** 0.5 / 1e6, "--", color="0.5", lw=1.2,
                     label="Chinchilla  $\\sqrt{C/120}$")
        ax2.set_xscale("log"); ax2.set_yscale("log")
        ax2.set_xlabel("compute budget  $C$  (FLOPs)")
        ax2.set_ylabel("compute-optimal size  $N_{opt}$  (millions)")
        ax2.legend(frameon=False, loc="best")
        fig2.tight_layout()
        fig2.savefig(os.path.join(out_dir, "n_opt_scaling.png"), bbox_inches="tight")
    print(f"wrote {out_dir}/isoflop_panels.png" + (" and n_opt_scaling.png" if law else ""))


def make_allocation_plot(nopt, spreads, out_dir, U_D_by_spread):
    """Muennighoff-form compute-optimal allocation: N_opt vs D_opt=C/C_tok(N_opt),
    with the Chinchilla D=20N reference and an epochs (D/U_D) top axis.

    U_D_by_spread maps spread -> its own unique-token count. Each curve's points are
    annotated with epochs computed from THAT spread's U_D; the shared top axis uses
    the median U_D (the corpora agree to within a couple of percent) as a reference.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, NullLocator, NullFormatter
    import flops, numpy as np
    def ctok(N):
        d = flops.shape_for_target_params(N, aspect_ratio=64).n_embd
        return flops.flops_per_token(max(1, d//64), max(1, d//64), d, 1024, 8)["total"]
    col = {"narrow": "#1f5fa8", "medium": "#e08214", "broad": "#6a3d9a"}
    lab = {"narrow": "narrow (0.026)", "medium": "medium (0.073)", "broad": "broad (0.250)"}
    present = [sp for sp in spreads if len(nopt.get(sp, {})) >= 1]
    if not present:
        return
    uds = [U_D_by_spread[sp] for sp in present if sp in U_D_by_spread] or [0.77e9]
    U_D_axis = float(np.median(uds))
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    allD = []
    for sp in present:
        d = nopt[sp]; U_sp = U_D_by_spread.get(sp, U_D_axis)
        Cs = sorted(d); N = np.array([d[C] for C in Cs]); D = np.array([C/ctok(d[C]) for C in Cs])
        allD += list(D)
        ax.plot(D, N, "-o", color=col.get(sp,"k"), ms=7, mec="white", mew=0.6, lw=1.6,
                label=lab.get(sp, sp), zorder=5)
        # annotate each spread's top point with epochs from ITS OWN U_D
        imax = int(np.argmax(D))
        ax.annotate(f"{D[imax]/U_sp:.1f} ep", (D[imax], N[imax]),
                    textcoords="offset points", xytext=(6, -2), fontsize=7,
                    color=col.get(sp,"k"))
    xs = np.logspace(np.log10(min(allD)*0.6), np.log10(max(allD)*1.6), 50)
    ax.plot(xs, xs/20.0, "--", color="0.5", lw=1.3, label="Chinchilla  $D=20N$", zorder=3)
    ax.axvline(U_D_axis, color="0.75", lw=1.0, ls=":", zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training tokens  $D$"); ax.set_ylabel("parameters  $N$")
    sec = ax.secondary_xaxis("top", functions=(lambda d: d/U_D_axis, lambda e: e*U_D_axis))
    ep = [e for e in [0.1,0.2,0.5,1,2,5,10] if min(allD)/U_D_axis*0.5 <= e <= max(allD)/U_D_axis*2]
    sec.set_xticks(ep); sec.xaxis.set_major_formatter(FixedFormatter([str(e) for e in ep]))
    sec.xaxis.set_minor_locator(NullLocator()); sec.xaxis.set_minor_formatter(NullFormatter())
    sec.set_xlabel("epochs  ($D/U_D$, median corpus; per-point labels use each spread's own $U_D$)",
                   fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Compute-optimal allocation (Muennighoff form)", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "allocation.png"), bbox_inches="tight")
    print(f"wrote {out_dir}/allocation.png  (U_D median={U_D_axis/1e9:.3f}Gb)")


if __name__ == "__main__":
    main()
