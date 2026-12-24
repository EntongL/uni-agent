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
    ge = s >= 0.5
    ge = ge.to(tl.float32)
    ge = ge.to(X.dtype.element_ty)
    tl.store(Out + offs, ge, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        N = x_flat.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x_flat, out_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
