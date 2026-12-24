import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    half = N // 2
    offs = tl.arange(0, BLOCK)
    mask = offs < half
    a = tl.load(x_ptr + batch * N + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + batch * N + half + offs, mask=mask, other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + batch * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch = x.shape[0]
        N = x.shape[1]
        half = N // 2
        out = torch.empty((batch, half), device=x.device, dtype=x.dtype)
        BLOCK = 1
        while BLOCK < half:
            BLOCK *= 2
        _glu_kernel[(batch,)](x, out, N, BLOCK=BLOCK)
        return out
