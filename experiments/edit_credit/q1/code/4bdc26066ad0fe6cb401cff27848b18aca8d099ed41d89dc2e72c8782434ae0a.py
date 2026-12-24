import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # tanh
    exp_pos = tl.exp(2.0 * x)
    exp_neg = tl.exp(-2.0 * x)
    tanh_x = (exp_pos - exp_neg) / (exp_pos + exp_neg)
    # sigmoid of tanh
    exp_neg_t = tl.exp(-tanh_x)
    sig = 1.0 / (1.0 + exp_neg_t)
    tl.store(Out + offsets, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
