import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x shape: (batch, N) where N = in_features
    # GLU(dim=1): split last dim in half, a * sigmoid(b)
    # result shape: (batch, N // 2)
    batch = tl.program_id(0)
    half_n = N // 2
    offs = tl.arange(0, BLOCK_N)
    mask = offs < half_n
    # Load first half (a) and second half (b)
    a = tl.load(x_ptr + batch * N + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + batch * N + half_n + offs, mask=mask, other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + batch * half_n + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch, N // 2), device=x.device, dtype=x.dtype)
        BLOCK_N = max(16, triton.next_power_of_2(N // 2))
        _glu_kernel[(batch,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
