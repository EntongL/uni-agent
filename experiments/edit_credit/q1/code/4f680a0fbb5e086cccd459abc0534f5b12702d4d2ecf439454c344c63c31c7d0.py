import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.sigmoid(x)
    res = (s >= 0.5).to(tl.int8)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
