import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_bool_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, n_elements, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / n_elements
    var = total_sq / n_elements - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))
    tl.store(out_ptr, (std != 0.0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), dtype=torch.uint8, device=x.device)
        _std_bool_kernel[(1,)](x, out, n, BLOCK_SIZE=1024)
        return out.to(torch.bool)
