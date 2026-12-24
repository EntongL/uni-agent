import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    for off in range(0, N, BLOCK * total):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        tl.store(Out + tl.program_id(0) * 0 + (idx - off), diff * diff, mask=mask)


@triton.jit
def _relu_mse_reduce_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    count = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for off in range(0, N, BLOCK * total):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        acc += diff * diff
        count += tl.where(mask, 1, 0).to(X.dtype.element_ty)
    tl.store(Out + tl.program_id(0), tl.sum(acc))
    tl.store(Out + total + tl.program_id(0), tl.sum(count))


@triton.jit
def _finalize_kernel(PartSum, PartCount, Out, NumProg):
    total = tl.load(PartCount + NumProg)
    s = tl.load(PartSum)
    tl.store(Out, tl.sum(s) / total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        n = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu_mse_reduce_kernel[grid](x, y, out, n, BLOCK=256)
        return out
