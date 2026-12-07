"""Background GPU workload (the protected property S), run as its OWN process next to the challenger.

    python background.py <mode> <ready_file> <stats_file> [seed]

mode is one of
    gpt2_infer    GPT-2 small (124M), forward passes only
    gpt2m_infer   GPT-2 medium (355M), forward passes only
    gpt2_train    GPT-2 small, full training steps with AdamW
All use random token batches of fixed shape (BATCH x SEQ), fp32. After WARMUP iterations the script writes
<ready_file> so the challenger knows the load is up; it then loops until it receives SIGTERM, and finally writes
its iteration count and rate to <stats_file> (JSON).
"""
import json
import signal
import sys
import time

import torch
from transformers import AutoModelForCausalLM

BATCH, SEQ, WARMUP = 8, 256, 10
MODELS = {"gpt2_infer": "gpt2", "gpt2m_infer": "gpt2-medium", "gpt2_train": "gpt2"}


MODELS.update({
    "gpt2l_infer": "gpt2-large", "gpt2xl_infer": "gpt2-xl",
    "opt350_infer": "facebook/opt-350m", "opt1300_infer": "facebook/opt-1.3b",
    "pythia410_infer": "EleutherAI/pythia-410m", "pythia1400_infer": "EleutherAI/pythia-1.4b",
})


def main():
    mode, ready_file, stats_file = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    torch.manual_seed(seed)

    stop = False
    def on_term(*_):                      # SIGTERM from the challenger: finish the current iteration and exit
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, on_term)

    model = AutoModelForCausalLM.from_pretrained(MODELS[mode]).cuda()
    train = mode.endswith("_train")
    if train:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    else:
        model.eval()

    def step():
        ids = torch.randint(0, model.config.vocab_size, (BATCH, SEQ), device="cuda")
        if train:
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            with torch.inference_mode():
                model(input_ids=ids)
        torch.cuda.synchronize()          # one iteration = one finished batch


    for _ in range(WARMUP):
        step()
    open(ready_file, "w").write("ready")  # the load is warmed up; challenges may start

    n, t0 = 0, time.perf_counter()
    while not stop:
        step()
        n += 1
    dt = time.perf_counter() - t0
    json.dump(dict(mode=mode, model=MODELS[mode], batch=BATCH, seq=SEQ, iters=n, seconds=dt,
                   iters_per_s=n / dt if dt else 0.0), open(stats_file, "w"))


if __name__ == "__main__":   # only runs as a script, not on import
    main()
