import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics:  x = cos(x);  x += bias[0]  where bias is (1, H, W)
# broadcast over x of shape (B, 1, H, W).
# We precompute a per-element bias offset vector (n % (H*W)) on the host so the
# kernel is a single fused load per element: out = cos(x) + bias[bidx].
@triton.jit
def _cos_bias_kernel(X, B, BIDX, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    bidx = tl.load(BIDX + offs, mask=mask)
    b = tl.load(B + bidx, mask=mask)
    tl.store(Out + offs, tl.cos(x) + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        B, C, H, W = x.shape
        N = B * C * H * W
        HW = H * W
        out = torch.empty_like(x)
        bidx = (torch.arange(N, device=x.device) % HW).to(torch.int32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, self.bias[0], bidx, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
