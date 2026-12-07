"""STAGE 2: MID-style analysis of the Stage 1 data (runs locally, no GPU).

Framing (Abdelghafar & Kulp, MID): the verifier is AUTHORISED to learn Y = "the state is resident" (pass/fail).
The PROTECTED property S = which background workload the prover runs. Leakage = what the evidence the verifier
sees (the reply latency) reveals about S beyond Y. We therefore measure leakage only on challenges that PASSED.

    uv run --python 3.12 --with numpy --with pandas --with scikit-learn --with matplotlib \
        python stage2.py results/stage1_T4.csv

Sections (each prints its numbers; plots go to results/stage2_*.png, the printout to results/stage2_report.txt):
  1. verification utility: deadline, balanced accuracy of "pass = resident"
  2. leakage given Y: classifiers predicting the workload from (i) one latency, (ii) windows of 10; plug-in MI
  3. one-bit release: pass rate per workload with 95% CIs, and the implied MI
  4. mitigation: uniform random padding 0..D ms, utility and leakage vs D
"""
import sys
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/stage1_T4.csv"
CONDS = ["idle", "gpt2_infer", "gpt2m_infer", "gpt2_train"]
HEAVIEST, CHEAT = "gpt2_train", "offloaded_mt"
WINDOW = 10
SEED = 0

df = pd.read_csv(PATH)
hon = df[df.prover == "resident"].copy()                      # honest replies, all four workloads
cheats = df[df.prover != "resident"].copy()                   # cheats (only measured under HEAVIEST)


# ------------------------------------------------------------------------------------------------ helpers
def models():
    """The two classifiers the brief asks for: logistic regression and a small gradient-boosted tree."""
    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "boosted tree": HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.1,
                                                           random_state=SEED)}


def cv_bacc(model, X, y):
    """Balanced accuracy from stratified 5-fold cross-validation (every sample is predicted by a model
    that never saw it)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return balanced_accuracy_score(y, cross_val_predict(model, X, y, cv=cv))


def window_features(d, col="latency_ms"):
    """Split each (round, workload) block into consecutive windows of WINDOW passed challenges and summarise
    each window. Windows never mix workloads or rounds."""
    feats, labels = [], []
    for (_, cond), blk in d.sort_values(["round", "condition", "trial"]).groupby(["round", "condition"]):
        x = blk[col].to_numpy()
        for s in range(0, len(x) - WINDOW + 1, WINDOW):
            w = x[s:s + WINDOW]
            feats.append([w.mean(), w.std(), w.min(), *np.percentile(w, [10, 25, 50, 75, 90]), w.max()])
            labels.append(cond)
    return np.array(feats), np.array(labels)


def entropy(p):
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def plugin_mi(x_binned, y):
    """Plug-in mutual information I(X;Y) in bits from counts, plus the Miller-Madow bias-corrected value."""
    tab = pd.crosstab(x_binned, y).to_numpy().astype(float)
    n = tab.sum()
    mi = entropy(tab.sum(0) / n) + entropy(tab.sum(1) / n) - entropy(tab.ravel() / n)
    nz_rows, nz_cols = (tab.sum(1) > 0).sum(), (tab.sum(0) > 0).sum()
    bias = (nz_rows - 1) * (nz_cols - 1) / (2 * n * np.log(2))        # expected upward bias of the plug-in
    return mi, max(mi - bias, 0.0)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def deadline_for(h_lat_heavy, c_lat):
    """The brief's rule: midpoint between honest p99 and cheat p1, both under the heaviest load."""
    return (np.percentile(h_lat_heavy, 99) + np.percentile(c_lat, 1)) / 2


def leakage(passed, col="latency_ms", which=("logistic", "boosted tree")):
    """Balanced accuracy of predicting the workload among passed challenges: single latency and windows."""
    out = {}
    X1, y1 = passed[[col]].to_numpy(), passed.condition.to_numpy()
    Xw, yw = window_features(passed, col)
    for name, m in models().items():
        if name in which:
            out[("single", name)] = cv_bacc(m, X1, y1)
            out[("window", name)] = cv_bacc(m, Xw, yw)
    return out, len(y1), len(yw)


report = open("results/stage2_report.txt", "w")
class Tee:                                                    # print to the screen and the report file
    def write(self, s):
        sys.__stdout__.write(s)
        report.write(s)
    def flush(self):
        sys.__stdout__.flush()
        report.flush()

with redirect_stdout(Tee()):
    print(f"data: {PATH}  ({len(hon)} honest, {len(cheats)} cheat replies; GPU {df.gpu.iloc[0]}, K={df.k.iloc[0]:,})")

    # ============================================================== 1. verification utility (Y)
    print("\n=== 1. Verification utility (Y = state resident) ===")
    h_heavy = hon[hon.condition == HEAVIEST].latency_ms
    c_main = cheats[cheats.prover == CHEAT].latency_ms
    DL = deadline_for(h_heavy, c_main)
    print(f"deadline = midpoint(honest p99 under {HEAVIEST} = {np.percentile(h_heavy, 99):.3f}, "
          f"{CHEAT} p1 under {HEAVIEST} = {np.percentile(c_main, 1):.3f}) = {DL:.3f} ms")
    hon["passed"] = hon.latency_ms <= DL
    cheats["passed"] = cheats.latency_ms <= DL
    for c in CONDS:
        print(f"  honest pass rate, {c:>12}: {hon[hon.condition == c].passed.mean():.1%}")
    for p in cheats.prover.unique():
        print(f"  cheat pass rate,  {p:>12} (under {HEAVIEST}): {cheats[cheats.prover == p].passed.mean():.1%}")
    tpr, tnr = hon.passed.mean(), 1 - cheats.passed.mean()
    print(f"balanced accuracy of 'pass = resident' (all honest vs all cheats) = {(tpr + tnr) / 2:.3f}")
    print("caveat: cheats were only measured under the heaviest load, which is also where they are fastest to"
          " check against; honest replies come from all four workloads.")

    # ============================================================== 2. leakage of S given Y
    print("\n=== 2. Leakage: predicting the workload from PASSED challenges (chance = 0.25) ===")
    passed = hon[hon.passed]
    res, n1, nw = leakage(passed)
    print(f"  {n1} passed challenges -> {nw} windows of {WINDOW}")
    for (feat, name), b in res.items():
        print(f"  {feat:>6} latency, {name:>12}: balanced accuracy {b:.3f}")
    # label-shuffled baseline: what the same pipeline scores when there is nothing to find
    rng = np.random.default_rng(SEED)
    shuf = passed.copy()
    base = []
    for _ in range(10):
        shuf["condition"] = rng.permutation(passed.condition.to_numpy())
        base.append(leakage(shuf, which=("boosted tree",))[0][("single", "boosted tree")])
    print(f"  shuffled-label baseline (boosted tree, single, 10 shuffles): {np.mean(base):.3f} ± {np.std(base):.3f}")

    # sub-question: is the leak only 'idle vs busy', or can it tell the three busy workloads apart?
    busy = passed[passed.condition != "idle"]
    rb, _, _ = leakage(busy)
    print("  among the three BUSY workloads only (chance = 0.333):")
    for (feat, name), b in rb.items():
        print(f"    {feat:>6} latency, {name:>12}: balanced accuracy {b:.3f}")
    ib = passed.assign(condition=np.where(passed.condition == "idle", "idle", "busy"))
    ri, _, _ = leakage(ib)
    print(f"  idle vs busy (chance = 0.5): single {ri[('single', 'boosted tree')]:.3f}, "
          f"window {ri[('window', 'boosted tree')]:.3f} (boosted tree)")

    # stricter check: windows from the same contiguous block share time-of-run effects (clocks, temperature),
    # so random CV folds could reward recognising the BLOCK rather than the workload. Train on one round's
    # blocks, test on the other round's (each workload ran once per round, in reverse order in round 2).
    print("  cross-round check (train on round 1, test on round 2 and vice versa; boosted tree):")
    for label, d, chance in (("all four", passed, 0.25), ("three busy", busy, 1 / 3)):
        for feat in ("single", "window"):
            scores = []
            for tr, te in ((1, 2), (2, 1)):
                a, b = d[d["round"] == tr], d[d["round"] == te]
                if feat == "single":
                    Xa, ya, Xb, yb = a[["latency_ms"]].to_numpy(), a.condition.to_numpy(), b[["latency_ms"]].to_numpy(), b.condition.to_numpy()
                else:
                    (Xa, ya), (Xb, yb) = window_features(a), window_features(b)
                m = models()["boosted tree"].fit(Xa, ya)
                scores.append(balanced_accuracy_score(yb, m.predict(Xb)))
            print(f"    {label:>10}, {feat:>6}: {np.mean(scores):.3f} (per direction {scores[0]:.3f}, {scores[1]:.3f}; chance {chance:.3f})")

    # mutual information between discretised latency and the workload
    print("  mutual information I(latency; workload), latency cut into 20 equal-count bins:")
    bins = pd.qcut(passed.latency_ms, 20, labels=False, duplicates="drop")
    mi, mi_mm = plugin_mi(bins, passed.condition)
    mi_shuf = np.mean([plugin_mi(bins, rng.permutation(passed.condition.to_numpy()))[0] for _ in range(50)])
    print(f"    plug-in {mi:.3f} bits, Miller-Madow corrected {mi_mm:.3f} bits, shuffled-label plug-in "
          f"{mi_shuf:.3f} bits (maximum possible = log2(4) = 2 bits)")

    # confusion matrix of the windowed boosted tree, to see WHICH workloads get confused
    Xw, yw = window_features(passed)
    pred = cross_val_predict(models()["boosted tree"], Xw, yw,
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    print("  confusion matrix, windowed boosted tree (rows = true, cols = predicted):")
    print(pd.crosstab(pd.Series(yw, name="true"), pd.Series(pred, name="pred")).reindex(index=CONDS, columns=CONDS,
                                                                                       fill_value=0).to_string())

    # ============================================================== 3. one-bit release
    print("\n=== 3. One-bit release: verifier sees ONLY pass/fail ===")
    for c in CONDS:
        d = hon[hon.condition == c]
        k, n = int(d.passed.sum()), len(d)
        lo, hi = wilson(k, n)
        print(f"  {c:>12}: pass {k}/{n} = {k / n:.1%}  (95% CI {lo:.1%} - {hi:.1%})")
    mi1, mi1_mm = plugin_mi(hon.passed.astype(int), hon.condition)
    print(f"  I(pass bit; workload) = {mi1:.4f} bits plug-in, {mi1_mm:.4f} bits corrected")

    # ============================================================== 4. mitigation: random padding
    print("\n=== 4. Mitigation: add uniform random delay 0..D ms to every reply before release ===")
    Ds = [0, 0.5, 1, 2, 3, 5, 8, 12]
    n_rep = 5
    curves = {k: [] for k in ["verif", "single", "window", "verif_sd", "single_sd", "window_sd", "deadline"]}
    for D in Ds:
        v, s1, w1, dls = [], [], [], []
        for rep in range(n_rep):
            r = np.random.default_rng(100 + rep)
            hp = hon.assign(lat=hon.latency_ms + r.uniform(0, D, len(hon)))
            cp = cheats.assign(lat=cheats.latency_ms + r.uniform(0, D, len(cheats)))
            dl = deadline_for(hp[hp.condition == HEAVIEST].lat, cp[cp.prover == CHEAT].lat)
            v.append(((hp.lat <= dl).mean() + (cp.lat > dl).mean()) / 2)
            lk, _, _ = leakage(hp[hp.lat <= dl], col="lat", which=("boosted tree",))
            s1.append(lk[("single", "boosted tree")])
            w1.append(lk[("window", "boosted tree")])
            dls.append(dl)
        for key, vals in (("verif", v), ("single", s1), ("window", w1)):
            curves[key].append(np.mean(vals))
            curves[key + "_sd"].append(np.std(vals))
        curves["deadline"].append(np.mean(dls))
        print(f"  D = {D:>4} ms: deadline {np.mean(dls):6.2f} ms | verification bal.acc {np.mean(v):.3f} | "
              f"leakage bal.acc single {np.mean(s1):.3f}, window-of-{WINDOW} {np.mean(w1):.3f}   ({n_rep} pad draws)")

report.close()

# ------------------------------------------------------------------------------------------------ plots
fig, ax = plt.subplots(figsize=(8, 4.8))
for key, lab, c in (("verif", "verification: pass = resident", "black"),
                    ("single", "leakage: single latency (boosted tree)", "tab:orange"),
                    ("window", f"leakage: window of {WINDOW} (boosted tree)", "tab:red")):
    ax.errorbar(Ds, curves[key], yerr=curves[key + "_sd"], marker="o", capsize=3, label=lab, color=c)
ax.axhline(0.25, ls="--", c="gray", label="chance for leakage (4 workloads)")
ax.axhline(0.5, ls=":", c="gray", label="chance for verification")
ax.set_xlabel("random padding: uniform 0..D ms added to each reply")
ax.set_ylabel("balanced accuracy")
ax.set_ylim(0, 1.05)
ax.set_title("Privacy-utility frontier of random delay padding", fontsize=11)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig("results/stage2_padding_vs_D.png", dpi=140)

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(curves["window"], curves["verif"], "o-", c="tab:red", label=f"window of {WINDOW}")
ax.plot(curves["single"], curves["verif"], "o-", c="tab:orange", label="single latency")
for D, x, y in zip(Ds, curves["window"], curves["verif"]):
    ax.annotate(f"D={D:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax.axvline(0.25, ls="--", c="gray")
ax.set_xlabel("leakage: balanced accuracy predicting the workload (chance 0.25)")
ax.set_ylabel("verification balanced accuracy")
ax.set_title("Frontier: utility vs leakage as padding D grows", fontsize=11)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("results/stage2_frontier.png", dpi=140)
print("saved results/stage2_padding_vs_D.png, results/stage2_frontier.png, results/stage2_report.txt")
