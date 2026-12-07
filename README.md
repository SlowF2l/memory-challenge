# GPU memory challenges for AI compute verification

Two experiments measure how concurrent inference and training affect a timed memory challenge on an NVIDIA T4. Each challenge samples a 2 GiB buffer. Response times are measured on the prover and exclude network transit.

| Experiment | Code | Trial data | Figure |
| --- | --- | --- | --- |
| Fixed workloads | [stage1.py](stage1.py) | [CSV](results/stage1_T4.csv) | [Figure 1](Figure-1-fixed-workload-latency.png) |
| Scheduled switches between GPT-2 inference and training | [scheduled_inference_training.py](scheduled_inference_training.py) | [CSV](results/scheduled_inference_training_T4.csv) | [Figure 2](Figure-2-scheduled-workload-latency.png) |

Median latency was 1.98 ms when idle, 3.08 ms during GPT-2 small inference, and 3.18 ms during GPT-2 small training. The fixed-workload CSV also includes medium-model inference and CPU-memory comparisons. In the scheduled run, all 3,735 replies met the previously selected 6.779 ms deadline. The challenge buffer remained on the GPU throughout.

## Reproduction

From the repository root, run these commands with an authenticated Modal account and T4 access:

```sh
modal run stage1.py
modal run scheduled_inference_training.py
```

To reproduce the deadline analysis locally from the saved measurements:

```sh
uv run --python 3.12 --with numpy --with pandas --with scikit-learn --with matplotlib python stage2.py results/stage1_T4.csv
```

[challenge.py](challenge.py) implements the timed response. [background.py](background.py) implements the fixed inference and training workloads. The [SASH proposal](https://www.aisafety.sg/blog/exploring-memory-exhaustion-as-a-verification-approach) describes the full-memory protocol that motivated this simplified benchmark.
