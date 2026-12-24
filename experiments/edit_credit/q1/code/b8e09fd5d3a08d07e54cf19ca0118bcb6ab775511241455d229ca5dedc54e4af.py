import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, n_elements: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Total element count as a Python float, kept as a constexpr so it never
    # touches a tensor dtype at compile time.
    N = n_elements * 1.0

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # First pass: mean over the whole tensor.
    local_sum = tl.sum(x)
    mean = tl.sum(local_sum) / N

    # Second pass: sum of squared deviations.
    dx = x - mean
    local_sq = tl.sum(dx * dx)
    sumsq = tl.sum(local_sq)

    # Unbiased (sample) standard deviation, matching torch.std default.
    # Only its zero / nonzero status is ever used, so the exact value does
    # not matter; this keeps the whole kernel in fp32.
    std = tl.sqrt(sumsq / (N - 1.0))

    # torch.all over a single scalar tensor is just (scalar != 0).
    result = (std != 0.0)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _std_all_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
