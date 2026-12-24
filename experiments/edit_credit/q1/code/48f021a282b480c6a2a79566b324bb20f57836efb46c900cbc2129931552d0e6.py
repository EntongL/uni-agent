import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_mean_kernel(
    x_ptr,
    out_ptr,
    mean_ptr,
    M,   # number of rows (batch)
    N,   # flattened columns per row
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    npg = tl.num_programs(0)

    for r in range(pid0, M, npg):
        base = x_ptr + r * N
        acc = 0.0
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(base + offs, mask=mask, other=0.0)
            acc += tl.sum(v, axis=0)
        mval = tl.load(mean_ptr)
        tl.store(out_ptr + r, acc / N + mval)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        orig_shape = x.shape
        flat = x.reshape(-1)
        numel = flat.numel()
        C = orig_shape[self.mean_dim]
        N = numel // C
        rows = numel // (C * N)

        out = torch.empty((rows,), dtype=x.dtype, device=x.device)

        BLOCK = 256
        grid = (256,)
        _row_mean_kernel[grid](
            flat,
            out,
            self.mean,
            rows,
            N,
            BLOCK=BLOCK,
        )
        return out
