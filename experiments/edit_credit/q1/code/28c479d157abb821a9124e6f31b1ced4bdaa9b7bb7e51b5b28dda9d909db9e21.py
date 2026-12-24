import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(x_ptr, out_ptr, isneginf_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    isneginf_val = tl.load(isneginf_ptr)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for _ in range(0, (n_elements - pid * BLOCK_SIZE + nprog * BLOCK_SIZE - 1) // (nprog * BLOCK_SIZE)):
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # LeakyReLU default negative_slope = 0.01
        leaky = tl.where(x > 0, x, 0.01 * x)
        isneginf = leaky == float("-inf")
        result = isneginf.to(tl.float32) + isneginf_val
        tl.store(out_ptr + offs, result, mask=mask)
        offs += nprog * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _leaky_isneginf_kernel[grid](x, out, self.isneginf, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
