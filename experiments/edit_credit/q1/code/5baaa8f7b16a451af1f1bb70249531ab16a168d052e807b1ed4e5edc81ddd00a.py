import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = n_elements
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, num * BLOCK):
        idx = base + offs
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        xr = tl.maximum(x, 0)
        diff = xr - y
        sq = diff * diff
        tl.store(out_ptr + idx, sq, mask=mask)


@triton.jit
def _mean_kernel(sq_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = n_elements
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, num * BLOCK):
        idx = base + offs
        mask = idx < total
        v = tl.load(sq_ptr + idx, mask=mask, other=0.0)
        acc += v
    # reduce within block then atomically accumulate
    s = tl.sum(acc)
    tl.atomic_add(out_ptr, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        sq = torch.empty_like(x)
        total = torch.zeros(1, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        _relu_mse_kernel[(1,)](x, y, sq, n, BLOCK=BLOCK)
        _mean_kernel[(1,)](sq, total, n, BLOCK=BLOCK)
        loss = total / n
        return loss
