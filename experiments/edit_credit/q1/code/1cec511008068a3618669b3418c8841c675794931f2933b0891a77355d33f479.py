import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        diff = x - y
        tl.store(out_ptr + offs, diff * diff, mask=mask)


@triton.jit
def _reduce_sum_kernel(inp_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        v = tl.load(inp_ptr + offs, mask=mask, other=0.0)
        total += tl.sum(v)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        dev = x.device
        sq = torch.empty(x.shape, device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _relu_mse_kernel[(256,)](x, y, sq, numel, BLOCK=1024)
        _reduce_sum_kernel[(1,)](sq, out, numel, BLOCK=1024)
        loss = out / numel
        return loss
