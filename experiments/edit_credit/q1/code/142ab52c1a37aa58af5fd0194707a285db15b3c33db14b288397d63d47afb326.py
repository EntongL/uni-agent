import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_transpose_kernel(X_ptr, OUT_ptr, M, N,
                                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < M * N
    r = offs // N
    c = offs % N
    x_rc = tl.load(X_ptr + r * N + c, mask=row_mask)
    x_cr = tl.load(X_ptr + c * N + r, mask=row_mask)
    a = x_rc > 0.0
    b = x_cr > 0.0
    out = a | b
    tl.store(OUT_ptr + offs, out, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        total = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_logical_or_transpose_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
