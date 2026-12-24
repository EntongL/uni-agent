import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_fused_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = 2 * sigmoid(2x) - 1 ; then sigmoid(tanh(x))
    two_x = 2.0 * x
    # expm1 stable
    e2x = tl.exp(two_x)
    sig_2x = e2x / (1.0 + e2x)
    tanh_x = 2.0 * sig_2x - 1.0
    # sigmoid(tanh_x) = 1 / (1 + exp(-tanh_x)); tanh_x in (-1,1) so safe
    neg_tanh = -tanh_x
    e = tl.exp(neg_tanh)
    y = 1.0 / (1.0 + e)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_sigmoid_fused_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
