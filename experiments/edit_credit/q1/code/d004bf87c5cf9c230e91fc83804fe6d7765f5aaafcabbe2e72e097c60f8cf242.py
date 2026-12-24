import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, out_cols, BLOCK_N: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # x shape: (batch, N) where N = in_features
    # GLU(dim=1): split last dim in half, a * sigmoid(b)
    # result shape: (batch, N // 2)
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles one batch row
    half_n = N // 2
    # load a = x[:, :half_n], b = x[:, half_n:]
    cols_a = tl.arange(0, BLOCK_N)
    cols_b = tl.arange(0, BLOCK_N)
    a = tl.load(x_ptr + pid * N + cols_a, mask=cols_a < half_n, other=0.0)
    b = tl.load(x_ptr + pid * N + half_n + cols_b, mask=cols_b < half_n, other=0.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + pid * half_n + cols_a, result, mask=cols_a < half_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = x.shape[1]
        half_n = n // 2
        out = torch.empty((batch, half_n), device=x.device, dtype=x.dtype)
        BLOCK_N = 64
        _glu_kernel[(batch,)](x, out, n, half_n, BLOCK_N=BLOCK_N, BLOCK_OUT=1)
        return out
