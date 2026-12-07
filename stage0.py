"""STAGE 0 (hardened): the challenge on its own, honest prover vs several cheating provers.

Conditions (all answer the SAME nonce each trial, round-robin, so drift hits them equally and y must match):
  resident         honest: the whole buffer is in GPU memory
  offloaded_1t     whole buffer in pinned CPU RAM, gathered by one CPU thread (the original naive cheat)
  offloaded_mt     whole buffer in pinned CPU RAM, gathered by `threads` CPU threads in parallel
  partial_<p>      only p% of the buffer kept on the GPU, the rest in CPU RAM; GPU and CPU gather in parallel
The run is repeated for each K in --ks (more random reads per challenge = bigger gap, if the cheat is slower
per read).

Run (CSV lands in the Modal volume `memchal-results` and is downloaded to ./results/):
    modal run stage0.py                                  # T4, 2 GB, K = 100k and 1M, 8 CPU threads
    modal run stage0.py --gpu A10G --ks 100000,1000000,4000000
"""
import csv
import os
import subprocess
import time

import modal

app = modal.App("memchal-stage0")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy")
         .add_local_python_source("challenge"))
vol = modal.Volume.from_name("memchal-results", create_if_missing=True)
THREADS = 8                       # CPU cores requested for the container, and the multi-threaded cheater's threads


@app.function(image=image, gpu="T4", cpu=THREADS, timeout=600, memory=16384, volumes={"/results": vol})
def stage0(buffer_gb: float, ks: list[int], partials: list[float], n_trials: int, n_warmup: int,
           buffer_seed: int, nonce_seed: int, out_name: str) -> dict:
    import numpy as np
    import torch
    from challenge import answer_offloaded, answer_offloaded_mt, answer_partial, answer_resident, shutdown_pool

    torch.set_num_threads(1)      # the cheaters' parallelism is our explicit thread pool, nothing hidden

    # --- environment info, written into every CSV row ---
    gpu_name = torch.cuda.get_device_name(0)
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    meta = dict(gpu=gpu_name, driver=driver, torch=str(torch.__version__), cuda=str(torch.version.cuda),
                buffer_gb=buffer_gb, cpu_threads=THREADS, buffer_seed=buffer_seed, nonce_seed=nonce_seed)
    print(meta, flush=True)

    # --- the declared state: random int32 data, once on the GPU and once in pinned CPU RAM ---
    n = int(buffer_gb * 2**30) // 4                                     # number of int32 elements
    g = torch.Generator(device="cuda").manual_seed(buffer_seed)
    buf_gpu = torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device="cuda", generator=g)
    buf_cpu = buf_gpu.cpu().pin_memory()                                # identical copy for the cheaters
    torch.cuda.synchronize()

    # Each prover is a function nonce, k -> (y, wall_ms, cuda_ms).
    provers = {
        "resident": lambda nonce, k: answer_resident(buf_gpu, nonce, k),
        "offloaded_1t": lambda nonce, k: answer_offloaded(buf_cpu, nonce, k),
        "offloaded_mt": lambda nonce, k: answer_offloaded_mt(buf_cpu, nonce, k, THREADS),
    }
    for p in partials:            # p = fraction kept on the GPU; views, so no extra memory is used
        n_gpu = int(n * p)
        provers[f"partial_{round(p * 100)}"] = (
            lambda nonce, k, n_gpu=n_gpu: answer_partial(buf_gpu[:n_gpu], buf_cpu[n_gpu:], nonce, k, THREADS))

    rng = np.random.default_rng(nonce_seed)                             # nonces: random 64-bit from a recorded seed
    rows, mismatches = [], 0
    for k in ks:
        t_k = time.time()
        for nonce in rng.integers(0, 2**63, size=n_warmup, dtype=np.int64):   # warm-up, discarded
            for f in provers.values():
                f(int(nonce), k)
        for t, nonce in enumerate(rng.integers(0, 2**63, size=n_trials, dtype=np.int64)):
            nonce = int(nonce)
            ys = set()
            for cond, f in provers.items():
                y, ms, cu = f(nonce, k)
                ys.add(y)
                rows.append(dict(condition=cond, k=k, trial=t, nonce=nonce, latency_ms=ms, cuda_ms=cu, y=y, **meta))
            mismatches += len(ys) != 1                                  # every prover must give the same y
        print(f"K={k}: done in {time.time() - t_k:.0f}s", flush=True)

    os.makedirs("/results", exist_ok=True)
    with open(f"/results/{out_name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    vol.commit()
    shutdown_pool()
    return dict(rows=len(rows), trials_with_y_mismatch=mismatches, **meta)   # small summary only


@app.local_entrypoint()
def main(gpu: str = "T4", buffer_gb: float = 2.0, ks: str = "100000,1000000", partials: str = "0.5,0.9",
         n_trials: int = 300, n_warmup: int = 20, buffer_seed: int = 0, nonce_seed: int = 1):
    out_name = f"stage0h_{gpu}_{buffer_gb:g}GB.csv"
    t = time.time()
    summary = stage0.with_options(gpu=gpu).remote(
        buffer_gb, [int(x) for x in ks.split(",")], [float(x) for x in partials.split(",")],
        n_trials, n_warmup, buffer_seed, nonce_seed, out_name)
    print(summary, f"({time.time() - t:.0f}s)")
    os.makedirs("results", exist_ok=True)
    with open(f"results/{out_name}", "wb") as f:                        # download the CSV from the volume
        for chunk in vol.read_file(out_name):
            f.write(chunk)
    print(f"downloaded results/{out_name}")
