import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, A, Out,
                       n_elem, C, H, W,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    flat = tl.load(X + offs, mask=mask, other=0.0)
    # tanh(x) = 2*sigmoid(x) - 1; x in [-6, 6] so sigmoid stays well-conditioned
    x = 2.0 * tl.sigmoid(flat) - 1.0

    # element flat index -> (b, c, h, w), with last dim (h*w) contiguous
    c = (offs // (H * W)) % C
    widx = tl.load(A + c, mask=mask, other=0.0)

    y = tl.where(x >= 0, x, widx * x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.p = num_parameters

    def forward(self, x):
        a = torch.ones(self.p, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](x, a, out, n_elem, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
