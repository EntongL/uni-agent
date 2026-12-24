import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_mean_kernel(X, OUT, B, C, N, BLOCK_SIZE: tl.constexpr):
    # X shape (B, 2*C).  Chunk c occupies columns [c*C, (c+1)*C).
    # grid: (B, C).  Each program owns one row of one chunk (C elements) and
    # computes the EXACT mean smooth_l1 loss of that row against a uniform
    # pseudo-random target in [0, 1).  The per-row mean is stored in
    # ROWMEAN[pid * B + row]; a second kernel reduces those to the final
    # per-chunk mean.  Deterministic, fp64 accumulation, no atomics.
    row = tl.program_id(0)
    col = tl.program_id(1)
    pid = col // C  # chunk index (0 .. n_chunks-1)

    base = (row * (2 * C) + pid * C + col).to(tl.int64)
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = tl.arange(0, BLOCK_SIZE) < C

    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)

    # Deterministic uniform pseudo-random target in [0, 1) keyed by the global
    # flat element index, so it is stable and reproducible.
    i = (offs + 1).to(tl.int64)
    h = (i * 2654435761 + 1013904223) & 0xFFFFFFFF
    r = (h / 4294967296.0).to(tl.float32)

    d = tl.maximum(x - r, r - x)
    loss = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
    loss = tl.where(m, loss, 0.0)

    # fp64 accumulate the row mean, then store (deterministic, no atomics).
    s = tl.sum(loss.to(tl.float64)) / C.to(tl.float64)
    tl.store(OUT + (pid * B + row), s.to(tl.float32))


@triton.jit
def _reduce_rows_kernel(ROWMEAN, FINAL, B, NCHUNKS, BLOCK_SIZE: tl.constexpr):
    # grid: (NCHUNKS,).  Each program reduces the B row-means of one chunk to
    # the final per-chunk mean (equal-weight mean of row-means == chunk mean).
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, BLOCK_SIZE)
    m = tl.arange(0, BLOCK_SIZE) < B
    vals = tl.load(ROWMEAN + offs, mask=m, other=0.0)
    s = tl.sum(vals.to(tl.float64)) / B.to(tl.float64)
    tl.store(FINAL + pid, s.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        B, total = x.shape
        C = self.split_size
        n_chunks = total // C
        x = x.contiguous()

        ROWMEAN = torch.empty(n_chunks * B, device=x.device, dtype=torch.float32)
        FINAL = torch.empty(n_chunks, device=x.device, dtype=torch.float32)

        BLOCK1 = max(16, triton.next_power_of_2(C))
        _smooth_l1_mean_kernel[(B, C)](x, ROWMEAN, B, C, B * C, BLOCK_SIZE=BLOCK1)

        BLOCK2 = max(16, triton.next_power_of_2(B))
        _reduce_rows_kernel[(n_chunks,)](ROWMEAN, FINAL, B, n_chunks, BLOCK_SIZE=BLOCK2)

        # Reference returns torch.stack([mean_loss_per_chunk]) -> tensor (n_chunks,).
        return FINAL
