import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_col_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per column j. Loads column values cos(x[i*N+j]) for i in [0, M),
    # applies inclusive cumulative sum along the row axis, and stores back.
    j = tl.program_id(0)
    offs_i = tl.arange(0, BLOCK_SIZE)
    mask = offs_i < M
    x_ptrs = X + offs_i * N + j
    vals = tl.load(x_ptrs, mask=mask, other=0.0)
    vals = tl.cos(vals)
    cs = tl.cumsum(vals, axis=0)
    out_ptrs = Out + offs_i * N + j
    tl.store(out_ptrs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        was_1d = False
        if x.dim() == 1:
            x = x.unsqueeze(1)
            was_1d = True
        elif x.dim() > 2:
            # Collapse leading dims into a single column-axis-free row block is not
            # required by the reference; fall back to 2D reshape on last dim.
            x = x.reshape(-1, x.shape[-1])
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, M))
        _cos_cumsum_col_kernel[(N,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        if was_1d:
            out = out.squeeze(1)
        return out
