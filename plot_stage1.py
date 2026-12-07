"""Stage 1 analysis: honest (resident) latency under each background workload, plus the cheats under the
heaviest load. Prints percentiles and whether a deadline still separates honest from cheat.

    uv run --python 3.12 --with numpy --with matplotlib python plot_stage1.py results/stage1_T4.csv
"""
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
m = rows[0]
conds = ["idle", "gpt2_infer", "gpt2m_infer", "gpt2_train"]
lat = lambda cond, prover: np.array([float(r["latency_ms"]) for r in rows
                                     if r["condition"] == cond and r["prover"] == prover])
rate = {c: np.mean([float(r["bg_iters_per_s"]) for r in rows if r["condition"] == c]) for c in conds}

print(f"GPU {m['gpu']} ({len({r['gpu_uuid'] for r in rows})} distinct GPU uuid), K={int(m['k']):,}, "
      f"rounds {sorted({r['round'] for r in rows})}")
print(f"{'background':>12} {'prover':>13} {'n':>4} {'median':>8} {'p1':>8} {'p99':>8} {'min':>8} {'max':>8}  bg it/s")
series = {}
for c in conds:
    series[(c, "resident")] = lat(c, "resident")
for p in ("offloaded_mt", "partial_90"):
    series[("gpt2_train", p)] = lat("gpt2_train", p)
for (c, p), x in series.items():
    print(f"{c:>12} {p:>13} {len(x):>4} {np.median(x):8.3f} {np.percentile(x, 1):8.3f} {np.percentile(x, 99):8.3f} "
          f"{x.min():8.3f} {x.max():8.3f}  {rate[c]:.2f}")

# Does one deadline still work? Honest under ALL loads vs cheats under the heaviest load.
hon_all = np.concatenate([series[(c, "resident")] for c in conds])
for p in ("offloaded_mt", "partial_90"):
    ch = series[("gpt2_train", p)]
    hon_heavy = series[("gpt2_train", "resident")]
    print(f"\n{p} under gpt2_train: honest max (all loads) {hon_all.max():.3f} ms, honest max (gpt2_train) "
          f"{hon_heavy.max():.3f} ms, cheat min {ch.min():.3f} ms")
    if hon_all.max() < ch.min():
        print("  SEPARATED by one deadline across all loads")
    else:
        cands = np.unique(np.concatenate([hon_all, ch]))
        bacc = [((hon_all <= d).mean() + (ch > d).mean()) / 2 for d in cands]
        d = cands[int(np.argmax(bacc))]
        print(f"  OVERLAP: best deadline {d:.3f} ms -> balanced acc {max(bacc):.3f} "
              f"(honest pass {(hon_all <= d).mean():.1%}, cheat pass {(ch <= d).mean():.1%})")

# --- figure: one panel per background condition, shared log x-axis ---
allx = np.concatenate(list(series.values()))
bins = np.logspace(np.log10(allx.min() * 0.95), np.log10(allx.max() * 1.05), 120)
fig, axes = plt.subplots(len(conds), 1, figsize=(10, 2.6 * len(conds)), sharex=True)
colors = {"resident": "tab:blue", "offloaded_mt": "tab:green", "partial_90": "tab:purple"}
for ax, c in zip(axes, conds):
    for (cc, p), x in series.items():
        if cc == c:
            ax.hist(x, bins=bins, alpha=0.65, color=colors[p], label=f"{p} (median {np.median(x):.2f} ms, n={len(x)})")
    ax.set_title(f"background: {c}" + (f"  ({rate[c]:.2f} it/s, batch {rows[[r['condition'] for r in rows].index(c)]['bg_batch']}"
                                       f" × seq {rows[[r['condition'] for r in rows].index(c)]['bg_seq']})" if c != "idle" else ""),
                 fontsize=10)
    ax.set_ylabel("challenges")
    ax.legend(fontsize=8, loc="upper right")
axes[-1].set_xscale("log")
axes[-1].set_xlabel("challenge latency: nonce received → y ready (ms, log scale)")
fig.suptitle(f"Stage 1: {m['gpu']}, {m['buffer_gb']} GB buffer resident, K = {int(m['k']):,}, "
             f"driver {m['driver']}, torch {m['torch']}", fontsize=10)
fig.tight_layout()
out = path.replace(".csv", "_hist.png")
fig.savefig(out, dpi=140)
print("\nsaved", out)
