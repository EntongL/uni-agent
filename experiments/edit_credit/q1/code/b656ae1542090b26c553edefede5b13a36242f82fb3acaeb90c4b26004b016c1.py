import torch
import triton
import triton.language as tl


@triton.jit
def _diag_partial_kernel(X_ptr, PART_ptr, D, stride_diag, tile_id, NPROG, BLOCK_SIZE: tl.constexpr):
    # Each program reduces a contiguous tile of diagonal offsets [start, start+tile_len).
    offs = tl.arange(0, BLOCK_SIZE)
    base = tl.program_id(0) * BLOCK_SIZE
    idx = base + offs
    mask = (idx < D) & (base < D)
    ptrs = X_ptr + idx * stride_diag
    val = tl.load(ptrs, mask=mask, other=0.0)
    part = tl.sum(val)
    tl.store(PART_ptr + tl.program_id(0), part)


@triton.jit
def _diag_reduce_kernel(PART_ptr, OUT_ptr, n_tiles, D):
    offs = tl.arange(0, 64)
    mask = offs < n_tiles
    vals = tl.load(PART_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    m = total / D
    tl.store(OUT_ptr, m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        D = R if R < C else C
        stride_diag = x.stride(0) + x.stride(1)
        dev = x.device
        dt = x.dtype

        BLOCK_SIZE = 32
        n_tiles = (D + BLOCK_SIZE - 1) // BLOCK_SIZE
        if n_tiles < 1:
            n_tiles = 1

        part = torch.empty(n_tiles, device=dev, dtype=dt)
        _diag_partial_kernel[(n_tiles,)](x, part, D, stride_diag, 0, n_tiles, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((), device=dev, dtype=dt)
        _diag_reduce_kernel[(1,)](part, out, n_tiles, D)
        return out
