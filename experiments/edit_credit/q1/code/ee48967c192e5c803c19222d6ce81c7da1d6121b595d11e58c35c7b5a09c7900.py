import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(X, OUT, B, M, dim1, dim2,
                               BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // M
    m = pid % M

    offs = tl.arange(0, BLOCK_M)
    mask = offs < M

    x1 = tl.load(X + b * dim2 + m, mask=mask)
    x2 = tl.load(X + b * dim2 + dim1 + m, mask=mask)

    res = (x1 != 0) | (x2 != 0)
    res_i = tl.where(res, 1, 0).to(OUT.dtype.element_ty)

    tl.store(OUT + b * M + m, res_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        B, C, H, W = x.shape
        dim1 = self.input_dim1
        dim2 = self.input_dim2
        M = dim2 - dim1

        out = torch.empty((B, M), device=x.device, dtype=torch.bool)

        X = x.reshape(B, -1)
        grid = (B * M,)
        _flatten_logical_or_kernel[grid](X, out, B, M, dim1, dim2, BLOCK_M=M)
        return out
