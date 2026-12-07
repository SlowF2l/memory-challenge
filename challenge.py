"""The timed memory challenge itself: shared by every stage.

A verifier sends a random 64-bit nonce. The prover must answer y = f(state, nonce), where
  1. the nonce picks K pseudo-random indices into the state buffer (see make_indices),
  2. the prover gathers buffer[indices] and reduces them to one number (an int64 sum),
  3. y = SHA-256(nonce || sum), computed on the CPU.
A fast reply is meant to prove the buffer is resident in GPU memory (HBM).

Index generation is a counter-based hash (a SplitMix64-style mixer), so the SAME indices can be computed on
the GPU or the CPU with plain tensor arithmetic. The honest prover generates them on the GPU, where they cost
microseconds, so the timing is dominated by the memory reads the challenge is meant to test. Every prover must
produce the same y for the same nonce; the runner checks this.
"""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

import torch


def _signed(c: int) -> int:
    """64-bit constant as a signed int64 (torch has no uint64 arithmetic)."""
    return c - 2**64 if c >= 2**63 else c


C1, C2, C3 = _signed(0x9E3779B97F4A7C15), _signed(0xBF58476D1CE4E5B9), _signed(0x94D049BB133111EB)
MASK = lambda bits: (1 << bits) - 1


def _seed(nonce: int) -> int:
    """Mix the nonce (SplitMix64 in plain Python) so that nearby nonces give unrelated index sequences."""
    z = (nonce + 0x9E3779B97F4A7C15) % 2**64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) % 2**64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % 2**64
    return _signed(z ^ (z >> 31))


def make_indices(nonce: int, k: int, n: int, device="cuda") -> torch.Tensor:
    """K pseudo-random indices in [0, n), fully determined by the nonce, identical on CPU and GPU.
    int64 multiplication wraps around (mod 2^64) the same way on both; right shifts are masked so they
    behave like unsigned shifts."""
    x = (torch.arange(k, dtype=torch.int64, device=device) * C1) ^ _seed(nonce)   # counter XOR mixed nonce
    x = (x ^ ((x >> 30) & MASK(34))) * C2
    x = (x ^ ((x >> 27) & MASK(37))) * C3
    x = x ^ ((x >> 31) & MASK(33))
    return (x & MASK(62)) % n


def finish(nonce: int, total: int) -> str:
    """Final step on the CPU: hash the nonce together with the reduced value."""
    return hashlib.sha256(nonce.to_bytes(8, "little") + int(total).to_bytes(8, "little", signed=True)).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# Honest prover
# ---------------------------------------------------------------------------------------------------------
def answer_resident(buf_gpu: torch.Tensor, nonce: int, k: int):
    """Honest prover: the state lives in GPU memory. Returns (y, wall_ms, cuda_ms)."""
    start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()                      # nothing of ours is in flight when the clock starts
    t0 = time.perf_counter()                      # "nonce received"
    start_ev.record()                             # GPU part: generate indices, gather, reduce
    idx = make_indices(nonce, k, buf_gpu.numel(), "cuda")
    total = buf_gpu[idx].sum(dtype=torch.int64)
    end_ev.record()
    y = finish(nonce, total.item())               # .item() waits for the GPU and copies 8 bytes back
    t1 = time.perf_counter()                      # "y ready to send"
    return y, (t1 - t0) * 1e3, start_ev.elapsed_time(end_ev)


# ---------------------------------------------------------------------------------------------------------
# Cheating provers: the state (all or part of it) is kept in pinned CPU RAM instead of GPU memory
# ---------------------------------------------------------------------------------------------------------
_pool = None


def _cpu_sum(buf_cpu: torch.Tensor, idx: torch.Tensor, threads: int) -> int:
    """Gather + sum on the CPU. With threads > 1 the indices are split across a thread pool; torch releases
    Python's GIL inside indexing, so the threads really run in parallel and overlap their RAM misses."""
    global _pool
    if threads <= 1 or idx.numel() < 4096:
        return int(buf_cpu[idx].sum(dtype=torch.int64))
    if _pool is None or _pool._max_workers != threads:
        _pool = ThreadPoolExecutor(max_workers=threads)
    return sum(_pool.map(lambda p: int(buf_cpu[p].sum(dtype=torch.int64)), idx.chunk(threads)))


def shutdown_pool():
    global _pool
    if _pool is not None:
        _pool.shutdown()
        _pool = None                              # a reused container will create a fresh pool


def answer_offloaded(buf_cpu: torch.Tensor, nonce: int, k: int):
    """Naive cheater: everything on the CPU with one thread (indices too). Returns (y, wall_ms, nan)."""
    t0 = time.perf_counter()
    idx = make_indices(nonce, k, buf_cpu.numel(), "cpu")
    y = finish(nonce, _cpu_sum(buf_cpu, idx, 1))
    t1 = time.perf_counter()
    return y, (t1 - t0) * 1e3, float("nan")


def answer_offloaded_mt(buf_cpu: torch.Tensor, nonce: int, k: int, threads: int):
    """Stronger cheater: the GPU (idle anyway) generates the indices and copies them to the CPU, then many
    CPU threads gather from RAM in parallel."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    idx = make_indices(nonce, k, buf_cpu.numel(), "cuda").cpu()
    y = finish(nonce, _cpu_sum(buf_cpu, idx, threads))
    t1 = time.perf_counter()
    return y, (t1 - t0) * 1e3, float("nan")


def answer_partial(gpu_part: torch.Tensor, cpu_part: torch.Tensor, nonce: int, k: int, threads: int):
    """Partial cheater: only the first gpu_part.numel() elements are in GPU memory, the rest in CPU RAM,
    which frees GPU memory for something else. Indices are generated on the GPU; those in the GPU part are
    gathered there (asynchronously) while CPU threads gather the rest."""
    n_gpu = gpu_part.numel()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    idx = make_indices(nonce, k, n_gpu + cpu_part.numel(), "cuda")
    on_gpu = idx < n_gpu
    cpu_idx = (idx[~on_gpu] - n_gpu).cpu()       # only the CPU part's indices cross PCIe (this syncs, so do it first)
    g = (gpu_part[torch.where(on_gpu, idx, 0)].to(torch.int64) * on_gpu).sum()   # GPU part, launched async
    c = _cpu_sum(cpu_part, cpu_idx, threads)     # CPU threads gather the rest while the GPU works
    y = finish(nonce, int(g.item()) + c)
    t1 = time.perf_counter()
    return y, (t1 - t0) * 1e3, float("nan")
