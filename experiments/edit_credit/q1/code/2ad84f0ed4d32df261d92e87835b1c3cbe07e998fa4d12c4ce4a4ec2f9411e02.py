import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    isnan = tl.isnan(x).to(tl.float32)
    # softmax over the row of isnan values
    m = tl.max(isnan, axis=0)
    exp = tl.exp(isnan - m)
    denom = tl.sum(exp, axis=0)
    result = exp / denom
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = self.in_features
        BLOCK_N = 128
        grid = (x.shape[0],)
        _isnan_softmax_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
