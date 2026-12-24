import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    # grid-stride loop over elements
    for off in range(0, N, total * BLOCK):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        rx = tl.maximum(x, 0.0)
        diff = rx - y
        tl.store(Out + idx, diff * diff, mask=mask)


@triton.jit
def _reduce_kernel(In, Out, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    for off in range(0, N, total * BLOCK):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(In + idx, mask=mask, other=0.0)
        tl.store(Out + idx, tl.sum(v))


@triton.jit
def _finalize_kernel(In, Out, N):
    acc = tl.zeros((1,), dtype=In.dtype.element_ty)
    for off in range(0, N):
        acc += tl.load(In + off)
    tl.store(Out, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        dev = x.device
        tmp = torch.empty((n,), device=dev, dtype=torch.float32)
        _relu_mse_kernel[(256,)](x, y, tmp, n, BLOCK=1024)
        partial = torch.empty((256,), device=dev, dtype=torch.float32)
        _reduce_kernel[(256,)](tmp, partial, n, BLOCK=1024)
        out = torch.empty((1,), device=dev, dtype=torch.float32)
        _finalize_kernel[(1,)](partial, out, 256)
        return out[0] / n
