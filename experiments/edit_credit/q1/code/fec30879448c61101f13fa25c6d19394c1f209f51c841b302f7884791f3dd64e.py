import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for off in range(0, N, total * BLOCK):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0)
        y = tl.load(Y + idx, mask=mask, other=0.0)
        rx = tl.maximum(x, 0.0)
        diff = rx - y
        acc += diff * diff
    tl.store(Out + tl.program_id(0), tl.sum(acc))


@triton.jit
def _finalize_kernel(In, Out, N: tl.constexpr):
    idx = tl.arange(0, N)
    v = tl.load(In + idx)
    tl.store(Out, tl.sum(v))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        dev = x.device
        partial = torch.empty((256,), device=dev, dtype=torch.float32)
        _relu_mse_kernel[(256,)](x, y, partial, n, BLOCK=1024)
        out = torch.empty((1,), device=dev, dtype=torch.float32)
        _finalize_kernel[(1,)](partial, out, 256)
        return out[0] / n
