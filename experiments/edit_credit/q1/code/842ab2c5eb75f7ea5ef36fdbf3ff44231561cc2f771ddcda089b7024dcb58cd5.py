import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # x: [N, M] contiguous, compute mean along dim 0 (N) for each column
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs * M + col, mask=mask, other=0.0)
    m = tl.sum(vals) / N
    tl.store(out_ptr + col, m)


@triton.jit
def _cat_kernel(x_ptr, mean_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # out: [N+1, M]; out[0] = mean, out[1:] = x
    # Tile over columns with BLOCK cols per program, loop rows.
    col0 = tl.program_id(0) * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    cmask = cols < M
    # row 0: mean
    tl.store(out_ptr + cols, tl.load(mean_ptr + cols, mask=cmask, other=0.0), mask=cmask)
    # rows 1..N: copy x
    for r in range(1, N + 1):
        tl.store(out_ptr + r * M + cols,
                 tl.load(x_ptr + (r - 1) * M + cols, mask=cmask, other=0.0),
                 mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        # Move reduction dim to front, flatten rest
        x_moved = torch.movedim(x, self.dim, 0)
        N = x_moved.shape[0]
        M = x_moved.numel() // N
        x_flat = x_moved.reshape(N, M)

        mean_flat = torch.empty(M, device=x.device, dtype=x.dtype)
        _mean_kernel[(M,)](x_flat, mean_flat, N, M, BLOCK=triton.next_power_of_2(N))

        out_flat = torch.empty(N + 1, M, device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (triton.cdiv(M, BLOCK),)
        _cat_kernel[grid](x_flat, mean_flat, out_flat, N, M, BLOCK=BLOCK)

        # out_flat is [N+1, M] with reduction dim at front; move it back to self.dim
        out_shape = list(shape)
        out_shape[self.dim] = N + 1
        out = out_flat.reshape(out_shape)
        out = torch.movedim(out, 0, self.dim)
        return out
