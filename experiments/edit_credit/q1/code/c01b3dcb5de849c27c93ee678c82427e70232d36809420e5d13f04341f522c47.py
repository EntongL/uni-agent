import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_mean_kernel(
    x_ptr,
    out_ptr,
    mean_ptr,
    N,   # flattened columns per row
    K,   # number of feature tiles per row
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)  # output row (batch)
    pid1 = tl.program_id(1)  # partial tile index

    offs = pid1 * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = x_ptr + pid0 * N
    for k in range(0, K):
        v = tl.load(base + offs, mask=mask, other=0.0)
        acc += v
    tl.atomic_add(out_ptr + pid0, acc, mask=mask)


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

        out = torch.zeros((rows,), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        K = triton.cdiv(N, BLOCK)
        grid = (rows, K)
        _row_mean_kernel[grid](
            flat,
            out,
            self.mean,
            N,
            K,
            BLOCK=BLOCK,
        )
        out = out / N
        out += self.mean
        return out
