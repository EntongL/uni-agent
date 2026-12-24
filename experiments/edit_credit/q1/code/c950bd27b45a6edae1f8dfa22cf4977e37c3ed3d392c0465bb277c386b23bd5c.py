import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    # sigmoid(x) = 1 / (1 + exp(-x))
    neg_exp_x = tl.exp(-x)
    sig_x = 1.0 / (1.0 + neg_exp_x)
    # silu(sig_x) = sig_x * sigmoid(sig_x) = sig_x / (1 + exp(-sig_x))
    sig_of_sig_x = 1.0 / (1.0 + tl.exp(-sig_x))
    out = sig_x * sig_of_sig_x
    tl.store(Y + block_offset, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_silu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
