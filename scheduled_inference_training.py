"""Challenge a resident buffer while an independent GPU job follows a fixed schedule."""
import csv
import random
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("scheduled-workload-comparison")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy", "transformers==4.48.3").add_local_python_source("challenge")
BACKGROUND = """
import time, torch
from transformers import GPT2Config, GPT2LMHeadModel
torch.manual_seed(128)
model = GPT2LMHeadModel(GPT2Config()).cuda()
optimizer = torch.optim.AdamW(model.parameters())
tokens = torch.randint(0, model.config.vocab_size, (2, 128), device="cuda")
def step(train):
    with torch.set_grad_enabled(train):
        out = model(tokens, labels=tokens if train else None, use_cache=False)
        if train:
            optimizer.zero_grad(set_to_none=True)
            out.loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
for train in (False, True):
    model.train(train)
    step(train)
start = time.monotonic() + 0.5
print(start, flush=True)
events = []
for i in range(20):
    target = start + i * 2
    time.sleep(max(0, target - time.monotonic()))
    train = bool(i % 2)
    model.train(train)
    events.append(time.monotonic())
    while time.monotonic() < target + 2:
        step(train)
print(*events, flush=True)
"""


@app.function(image=image, gpu="T4", timeout=600)
def run():
    import torch
    from bisect import bisect_right
    from challenge import answer_resident

    buf = torch.randint(0, 2**30, (2**29,), dtype=torch.int32, device="cuda")
    rng = random.Random(128)
    for _ in range(20):
        answer_resident(buf, rng.getrandbits(63), 1_000_000)
    with subprocess.Popen([sys.executable, "-c", BACKGROUND], stdout=subprocess.PIPE, text=True) as child:
        start = float(child.stdout.readline())
        rows = []
        while time.monotonic() < start + 40:
            time.sleep(rng.uniform(0.002, 0.012))
            nonce = rng.getrandbits(63)
            t = time.monotonic()
            _, latency, _ = answer_resident(buf, nonce, 1_000_000)
            rows.append((t, time.monotonic(), latency))
        events = list(map(float, child.stdout.readline().split()))
    assert child.returncode == 0 and len(events) == 20
    output = []
    for t, end, latency in rows:
        i = bisect_right(events, t) - 1
        if i < 0 or end > start + 40:
            continue
        age = 1000 * (t - events[i])
        phase = "inference" if i % 2 == 0 else "training"
        if bisect_right(events, end) != i + 1:
            group = "crossed boundary"
        else:
            group = ("first 50 ms " if age < 50 else "steady ") + phase
        output.append((i, age, group, latency))
    return output


@app.local_entrypoint()
def main():
    rows = run.remote()
    path = Path(__file__).parent / "results" / "scheduled_inference_training_T4.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase_index", "ms_since_transition", "group", "latency_ms"])
        writer.writerows(rows)
