import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # sigmoid = 1 / (1 + exp(-x))
    neg_x = -x.to(tl.float32)
    exp_neg_x = tl.exp(neg_x)
    sig = 1.0 / (1.0 + exp_neg_x)
    y = tl.sqrt(sig)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_sqrt_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
