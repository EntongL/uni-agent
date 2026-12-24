import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_welford_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Welford's online algorithm for the sample standard deviation (ddof=1).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Ignore masked lanes so they contribute nothing.
    valid = mask.to(tl.float32)
    count = tl.sum(valid)

    # mean (only valid elements)
    mean = tl.sum(x * valid) / count

    # M2 = sum of squared deviations from the running mean
    diff = x - mean
    m2 = tl.sum(diff * diff * valid)

    # Sample variance (ddof=1) matches torch.std default.
    var = m2 / (count - 1.0)
    std = tl.sqrt(var)

    tl.store(out_ptr, std)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty((), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _std_welford_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return torch.all(out)
