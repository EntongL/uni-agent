import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             X_LEN, Y_LEN,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < X_LEN
    mask_n = offs_n < Y_LEN
    mask = mask_m[:, None] & mask_n[None, :]
    xv = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)
    combined = xv[:, None] + yv[None, :]
    sig = tl.sigmoid(combined)
    out_ptrs = out_ptr + offs_m[:, None] * Y_LEN + offs_n[None, :]
    tl.store(out_ptrs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        X_LEN = x.shape[0]
        Y_LEN = y.shape[0]
        out = torch.empty((X_LEN, Y_LEN), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(X_LEN, BLOCK_M), triton.cdiv(Y_LEN, BLOCK_N))
        _meshgrid_sigmoid_kernel[grid](x, y, out, X_LEN, Y_LEN,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
