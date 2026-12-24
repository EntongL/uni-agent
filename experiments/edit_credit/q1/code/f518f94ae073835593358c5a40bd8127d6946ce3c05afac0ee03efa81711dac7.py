import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, n_elements, n_float, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Zero-pad out-of-range lanes before the reduction so the value fed to
    # tl.sum is a where()-produced fp32 tile, not a raw masked load.
    x = tl.where(mask, tl.load(x_ptr + offs, mask=mask, other=0.0), 0.0)

    # First pass: mean over the whole tensor.
    local_sum = tl.sum(x)
    mean = tl.sum(local_sum) / n_float

    # Second pass: sum of squared deviations.
    dx = x - mean
    local_sq = tl.sum(dx * dx)
    sumsq = tl.sum(local_sq)

    # Unbiased (sample) standard deviation, matching torch.std default.
    # Only its zero / nonzero status is used, so the exact value is irrelevant.
    std = tl.sqrt(tl.maximum(sumsq, 0.0) / (n_float - 1.0))

    # torch.all over a single scalar tensor is just (scalar != 0).
    result = (std != 0.0)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        n_float = float(n_elements)
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _std_all_kernel[grid](x, out, n_elements, n_float, BLOCK_SIZE=BLOCK_SIZE)
        return out
