"""STAGE 1: challenge latency while a background workload shares the GPU (the protected property S).

One remote call = one ROUND, in a single container (so all conditions share the same physical GPU):
  for each background condition (idle, gpt2_infer, gpt2m_infer, gpt2_train):
      start background.py as a SEPARATE process (own CUDA context), wait until it has warmed up,
      run n_per_round honest challenges (buffer RESIDENT), then stop the background process.
  Under the heaviest load (gpt2_train) it also runs the cheats: offloaded_mt and partial_90 alternating.
Before each challenge the challenger sleeps a random 0-20 ms, so challenges land at random points of the
background loop (a real verifier would not be synchronised with it either).
Round 2 runs the conditions in reverse order, so slow drift cannot masquerade as a condition effect.
Each round writes its own CSV to the volume; the local entrypoint downloads and concatenates them.

    modal run stage1.py                        # T4, 2 GB buffer, K = 1M, 2 rounds x 150 = 300 per condition
    modal run stage1.py --gpu A10G
"""
import csv
import json
import os
import subprocess
import sys
import time

import modal

app = modal.App("memchal-stage1")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "transformers")
         .add_local_python_source("challenge", "background"))
vol = modal.Volume.from_name("memchal-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
THREADS = 8
CONDITIONS = ["idle", "gpt2_infer", "gpt2m_infer", "gpt2_train"]
SIZE_CONDITIONS = ["idle", "gpt2_infer", "gpt2m_infer", "gpt2l_infer", "gpt2xl_infer"]
FAMILY_CONDITIONS = SIZE_CONDITIONS + ["opt350_infer", "opt1300_infer", "pythia410_infer", "pythia1400_infer"]
HEAVIEST = "gpt2_train"


@app.function(image=image, gpu="T4", cpu=THREADS, timeout=600, memory=16384,
              volumes={"/results": vol, "/root/.cache/huggingface": hf_cache})
def stage1_round(round_idx: int, buffer_gb: float, k: int, n_per_round: int, n_cheat_per_round: int,
                 n_warmup: int, buffer_seed: int, out_name: str, larger_models: bool = False, model_families: bool = False) -> dict:
    import numpy as np
    import torch
    import background
    from challenge import answer_offloaded_mt, answer_partial, answer_resident, shutdown_pool

    torch.set_num_threads(1)
    nonce_seed = 1000 + round_idx                  # fresh nonces every round, recorded
    gap_seed = 2000 + round_idx                    # random pauses between challenges, recorded
    bg_seed = 3000 + round_idx                     # background workload's random tokens, recorded

    smi = lambda q: subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.strip()
    meta = dict(gpu=torch.cuda.get_device_name(0), gpu_uuid=smi("uuid"), driver=smi("driver_version"),
                torch=str(torch.__version__), cuda=str(torch.version.cuda), buffer_gb=buffer_gb, k=k,
                round=round_idx, buffer_seed=buffer_seed, nonce_seed=nonce_seed, gap_seed=gap_seed,
                bg_seed=bg_seed, cpu_threads=THREADS)
    print(meta, flush=True)

    # --- declared state (same as stage 0) ---
    n = int(buffer_gb * 2**30) // 4
    g = torch.Generator(device="cuda").manual_seed(buffer_seed)
    buf_gpu = torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device="cuda", generator=g)
    provers = {"resident": lambda nonce: answer_resident(buf_gpu, nonce, k)}
    if not (larger_models or model_families):
        buf_cpu = buf_gpu.cpu().pin_memory()
        n90 = int(n * 0.9)
        provers["offloaded_mt"] = lambda nonce: answer_offloaded_mt(buf_cpu, nonce, k, THREADS)
        provers["partial_90"] = lambda nonce: answer_partial(buf_gpu[:n90], buf_cpu[n90:], nonce, k, THREADS)
    rng_nonce, rng_gap = np.random.default_rng(nonce_seed), np.random.default_rng(gap_seed)
    for nonce in rng_nonce.integers(0, 2**63, size=n_warmup, dtype=np.int64):   # warm up every prover, idle GPU
        for f in provers.values():
            f(int(nonce))

    def start_background(mode):
        """Launch background.py in its own process and block until it reports it is warmed up."""
        ready, stats = f"/tmp/ready_{mode}", f"/tmp/stats_{mode}.json"
        for p in (ready, stats):
            if os.path.exists(p):
                os.remove(p)
        proc = subprocess.Popen([sys.executable, background.__file__, mode, ready, stats, str(bg_seed)])
        t = time.time()
        while not os.path.exists(ready):
            if proc.poll() is not None:
                raise RuntimeError(f"background {mode} exited with code {proc.returncode}")
            if time.time() - t > (420 if larger_models or model_families else 180):
                raise RuntimeError(f"background {mode} not ready before the startup deadline")
            time.sleep(0.2)
        return proc, stats

    def stop_background(proc, stats):
        proc.terminate()                           # SIGTERM -> loop ends, stats written
        proc.wait(timeout=60)
        return json.load(open(stats))

    rows, wrong_y = [], 0
    conditions = SIZE_CONDITIONS if larger_models else CONDITIONS
    if model_families:
        conditions = FAMILY_CONDITIONS
    order = conditions if round_idx % 2 == 1 else conditions[::-1]
    for cond in order:
        t_c = time.time()
        proc, stats = (None, None) if cond == "idle" else start_background(cond)
        plan = [("resident", n_per_round)]
        if cond == HEAVIEST:
            plan.append(("cheats", n_cheat_per_round))
        block = []
        for which, count in plan:
            for t in range(count):
                prover = which if which == "resident" else ("offloaded_mt", "partial_90")[t % 2]
                gap = float(rng_gap.uniform(0, 20))
                time.sleep(gap / 1e3)
                nonce = int(rng_nonce.integers(0, 2**63, dtype=np.int64))
                y, ms, cu = provers[prover](nonce)
                block.append(dict(condition=cond, prover=prover, trial=t, nonce=nonce, gap_ms=gap,
                                  latency_ms=ms, cuda_ms=cu, y=y))
        bg = stop_background(proc, stats) if proc else dict(mode="idle", model="", batch=0, seq=0, iters_per_s=0.0)
        # correctness check (untimed, after the load is gone): every y must equal the honest answer
        for r in block:
            wrong_y += r["y"] != provers["resident"](r["nonce"])[0]
            r.update(bg_model=bg["model"], bg_batch=bg["batch"], bg_seq=bg["seq"],
                     bg_iters_per_s=round(bg["iters_per_s"], 3), **meta)
        rows += block
        print(f"round {round_idx} {cond}: {len(block)} challenges, background {bg['iters_per_s']:.2f} it/s, "
              f"{time.time() - t_c:.0f}s", flush=True)

    with open(f"/results/{out_name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    vol.commit()
    shutdown_pool()
    return dict(round=round_idx, rows=len(rows), wrong_y=wrong_y, gpu_uuid=meta["gpu_uuid"])


@app.local_entrypoint()
def main(gpu: str = "T4", buffer_gb: float = 2.0, k: int = 1_000_000, rounds: int = 2, n_per_round: int = 150,
         n_cheat_per_round: int = 150, n_warmup: int = 20, buffer_seed: int = 0, larger_models: bool = False, model_families: bool = False):
    os.makedirs("results", exist_ok=True)
    prefix = "stage1_sizes" if larger_models else "stage1"
    if model_families:
        prefix = "stage1_families"
    names = []
    for r in range(1, rounds + 1):                 # rounds run one after another, each a short remote call
        name = f"{prefix}_{gpu}_round{r}.csv"
        t = time.time()
        print(stage1_round.with_options(gpu=gpu, timeout=3600 if model_families else (1800 if larger_models else 600)).remote(r, buffer_gb, k, n_per_round, n_cheat_per_round,
                                                        n_warmup, buffer_seed, name, larger_models, model_families), f"({time.time() - t:.0f}s)")
        with open(f"results/{name}", "wb") as f:
            for chunk in vol.read_file(name):
                f.write(chunk)
        names.append(f"results/{name}")
    combined = f"results/{prefix}_{gpu}.csv"         # one combined CSV for stage 2
    with open(combined, "w", newline="") as out:
        for i, p in enumerate(names):
            lines = open(p).read().splitlines(keepends=True)
            out.writelines(lines if i == 0 else lines[1:])
    print(f"combined -> {combined}")
