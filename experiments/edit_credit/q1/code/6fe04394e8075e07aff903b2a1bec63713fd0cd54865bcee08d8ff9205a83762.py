import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = N
    # loop tiles across the flattened element range
    for off in range(pid * BLOCK, total, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        tl.store(OUT + idx, diff * diff, mask=mask)


@triton.jit
def _sum_kernel(PARTIAL, OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    n = tl.num_programs(0)
    for off in range(pid * BLOCK, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        v = tl.load(PARTIAL + idx, mask=idx < n, other=0.0)
        s += v
    tl.store(OUT, tl.sum(s))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        total = x.numel()
        dev = x.device
        partial = torch.empty(1, device=dev, dtype=torch.float32)
        out = torch.empty(1, device=dev, dtype=torch.float32)
        BLOCK = 1024
        grid = (256,)
        _relu_mse_kernel[grid](x, y, partial, total, BLOCK=BLOCK)
        # sum the 256 partial squares into a scalar, then divide by total
        _sum_kernel[(1,)](partial, out, BLOCK=1024)
        loss = out / total
        return loss
