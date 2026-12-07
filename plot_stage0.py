"""Stage 0 analysis: for each K, latency of the honest prover vs every cheater, and whether one deadline
separates honest from cheat.

    uv run --python 3.12 --with numpy --with matplotlib python plot_stage0.py results/stage0h_T4_2GB.csv

For each cheat it reports the gap between the honest MAX and the cheat MIN
(a clean deadline exists if max < min), and otherwise the best single deadline's balanced accuracy.
"""
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
meta = rows[0]
ks = sorted({int(r["k"]) for r in rows})
conds = list(dict.fromkeys(r["condition"] for r in rows))           # keep CSV order

# y must be identical across all provers for each (k, nonce)
ys = {}
for r in rows:
    ys.setdefault((r["k"], r["nonce"]), set()).add(r["y"])
print(f"(k, nonce) pairs where every prover gave the same y: {sum(len(v) == 1 for v in ys.values())}/{len(ys)}")

fig, axes = plt.subplots(len(ks), 1, figsize=(10, 3.8 * len(ks)))
for ax, k in zip(np.atleast_1d(axes), ks):
    lat = {c: np.array([float(r["latency_ms"]) for r in rows if r["condition"] == c and int(r["k"]) == k])
           for c in conds}
    hon = lat["resident"]
    cuda = np.array([float(r["cuda_ms"]) for r in rows if r["condition"] == "resident" and int(r["k"]) == k])
    print(f"\nK = {k:,}   (honest GPU part from CUDA events: median {np.median(cuda):.3f} ms)")
    print(f"{'condition':>14} {'median':>8} {'p1':>8} {'p99':>8} {'min':>8} {'max':>8}   vs honest")
    for c, x in lat.items():
        q = f"{np.median(x):8.3f} {np.percentile(x, 1):8.3f} {np.percentile(x, 99):8.3f} {x.min():8.3f} {x.max():8.3f}"
        if c == "resident":
            print(f"{c:>14} {q}   (honest)")
            continue
        if hon.max() < x.min():
            verdict = f"SEPARATED, gap {x.min() - hon.max():.3f} ms (deadline e.g. {(hon.max() + x.min()) / 2:.3f})"
        else:
            cands = np.unique(np.concatenate([hon, x]))
            bacc = [((hon <= d).mean() + (x > d).mean()) / 2 for d in cands]
            d = cands[int(np.argmax(bacc))]
            verdict = (f"OVERLAP: best deadline {d:.3f} ms -> balanced acc {max(bacc):.3f} "
                       f"(honest pass {(hon <= d).mean():.0%}, cheat pass {(x <= d).mean():.0%})")
        print(f"{c:>14} {q}   {verdict}")

    allx = np.concatenate(list(lat.values()))
    bins = np.logspace(np.log10(allx.min() * 0.95), np.log10(np.percentile(allx, 99.8) * 1.05), 120)
    for c, x in lat.items():
        ax.hist(x, bins=bins, alpha=0.6, label=f"{c} (median {np.median(x):.2f} ms)")
    ax.set_xscale("log")
    ax.set_xlabel("challenge latency: nonce received → y ready (ms, log scale)")
    ax.set_ylabel("challenges")
    ax.set_title(f"K = {k:,} random reads per challenge", fontsize=10)
    ax.legend(fontsize=8)
fig.suptitle(f"Stage 0: {meta['gpu']}, {meta['buffer_gb']} GB buffer, {meta['cpu_threads']} CPU threads, "
             f"driver {meta['driver']}, torch {meta['torch']}", fontsize=10)
fig.tight_layout()
out = path.replace(".csv", "_hist.png")
fig.savefig(out, dpi=140)
print("\nsaved", out)
