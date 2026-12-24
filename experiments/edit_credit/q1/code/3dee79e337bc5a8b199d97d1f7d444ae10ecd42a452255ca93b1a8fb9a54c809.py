import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_silu_kernel(X, Out, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    cond = x > threshold
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sig = tl.sigmoid(x)
    silu = x * sig
    res = tl.where(cond, silu, x)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = input_dim
        self.threshold = float(threshold)

    def forward(self, x):
        threshold = float(self.threshold)
        x_flat = x.contiguous()
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        # number of programs needed to cover n_elements with BLOCK_SIZE tiles
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gt_where_silu_kernel[grid](x_flat, out, threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
