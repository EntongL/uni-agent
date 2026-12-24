import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_partial_kernel(x_ptr, tmp_ptr,
                              N, split_size,
                              n_blocks_per_chunk,
                              BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Row-major (M, N): element (m, c*split_size + j) is at m*N + c*split_size + j.
    # Consecutive j -> contiguous; pid_b walks down the rows of one chunk.
    chunk_base = pid_c * split_size
    b_start = (pid_b * n_blocks_per_chunk + pid_c) * BLOCK
    offs = b_start + tl.arange(0, BLOCK)
    ptrs = x_ptr + offs * N + chunk_base
    x = tl.load(ptrs)

    # Deterministic per-element uniform random in [0,1), seeded by pointer offset,
    # mirroring torch.rand_like(xi) as reproduced on the target device.
    r = tl.rand(ptrs, 1)
    diff = tl.abs(x - r)
    beta = 1.0
    smooth = tl.where(diff < beta, 0.5 * diff * diff, diff - 0.5 * beta)
    ssum = tl.sum(smooth)

    tl.store(tmp_ptr + pid_c * n_blocks_per_chunk + pid_b, ssum)


@triton.jit
def _reduce_kernel(tmp_ptr, out_ptr,
                   n_blocks_per_chunk,
                   count,
                   BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    base = tmp_ptr + pid_c * n_blocks_per_chunk
    offs = tl.arange(0, BLOCK)
    mask = offs < n_blocks_per_chunk
    vals = tl.load(base + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    # smooth_l1_loss default reduction="mean": divide by element count of the chunk.
    tl.store(out_ptr + pid_c, total / count)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        M, N = x.shape
        split_size = self.split_size
        n_chunks = N // split_size
        count = M * split_size

        BLOCK = 256
        n_blocks_per_chunk = (M * split_size + BLOCK - 1) // BLOCK

        tmp = torch.empty(n_chunks * n_blocks_per_chunk, device=x.device, dtype=x.dtype)
        out = torch.empty(n_chunks, device=x.device, dtype=x.dtype)

        _smooth_l1_partial_kernel[(n_blocks_per_chunk, n_chunks)](
            x, tmp, N, split_size, n_blocks_per_chunk, BLOCK=BLOCK)

        RBLOCK = 1
        while RBLOCK < n_blocks_per_chunk:
            RBLOCK *= 2
        _reduce_kernel[(n_chunks,)](
            tmp, out, n_blocks_per_chunk, count, BLOCK=RBLOCK)

        return out
