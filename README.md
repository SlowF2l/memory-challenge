# GPU memory challenges for AI compute verification

This project measures what a verifier can learn from the time a GPU takes to answer a memory challenge. Each trial uses a nonce to select positions in a buffer. The prover reads those positions, sums their values and hashes the nonce and sum. Timing is local to the prover and excludes network transit.

## Experiments and data

| Experiment | Code | Measurements |
| --- | --- | --- |
| GPU and CPU memory access | `stage0.py`, `challenge.py` | `results/stage0*.csv` |
| Fixed workloads on a T4 | `stage1.py`, `background.py` | `results/stage1_T4.csv`; the two round files contain the same trials before concatenation |
| Scheduled idle and matrix-multiplication phases | `scheduled_transitions.py` | `results/scheduled_transitions_T4.csv` |
| Scheduled GPT-2 small inference and training phases | `scheduled_inference_training.py` | `results/scheduled_inference_training_T4.csv` |

In the fixed-workload experiment, the GPU-resident median response times were 1.98 ms when idle, 3.08 ms during GPT-2 small inference and 3.18 ms during GPT-2 small training with backpropagation and AdamW. The CSV also contains GPT-2 medium inference and trials served wholly or partly from CPU memory.

In the scheduled experiment, a randomly initialised GPT-2 small model alternated between inference and training independently of the challenge schedule. All 3,735 replies met the 6.779 ms deadline previously selected from the fixed-workload data. The challenged 2 GiB buffer stayed on the GPU throughout. This experiment does not establish how to identify training from a single reply or whether a prover could influence calibration.

![Fixed workloads](Figure-1-fixed-workload-latency.png)

![Scheduled workloads](Figure-2-scheduled-workload-latency.png)

## Reproduce the analysis

From the repository root, use Python 3.12 and uv to analyse the checked-in fixed-workload data. This writes the stage 2 report and analysis plots into `results/`.

```sh
uv run --python 3.12 --with numpy --with pandas --with scikit-learn --with matplotlib python stage2.py results/stage1_T4.csv
```

To repeat GPU measurements, use an authenticated Modal account with T4 access. A fresh checkout preserves the original CSVs in Git if a rerun writes to the same paths.

```sh
modal run stage0.py
modal run stage1.py
modal run scheduled_transitions.py
modal run scheduled_inference_training.py
```

## Protocol scope

The benchmark samples a synthetic buffer. The [SASH proposal](https://www.aisafety.sg/blog/exploring-memory-exhaustion-as-a-verification-approach) additionally calls for full-memory accounting, encoded writes, linked reads and zero-knowledge verification. The timing results concern the simplified challenge. See also [James Petrie’s research agenda](https://github.com/JamesPetrie/VerificationResearchAgenda/blob/main/VerificationResearchAgenda.pdf).
