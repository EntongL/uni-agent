import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_isneginf_kernel(x_ptr, isneginf_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    leaky = tl.where(x > 0, x, 0.01 * x)
    # Portable isneginf: v is -inf iff v < 0 and v is infinite.
    # Detect infinity arithmetically: v*v == inf only when v is infinite
    # (inf*inf=inf, -inf*-inf=inf, nan*nan=nan, finite*finite != inf for our range).
    v = leaky * leaky
    isinf = (v == float("inf")) & (v != float("nan"))
    isneg = tl.where(isinf & (leaky < 0), 1.0, 0.0)
    isneginf_val = tl.load(isneginf_ptr)
    res = isneg + isneginf_val
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _leaky_relu_isneginf_kernel[grid](x, self.isneginf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
