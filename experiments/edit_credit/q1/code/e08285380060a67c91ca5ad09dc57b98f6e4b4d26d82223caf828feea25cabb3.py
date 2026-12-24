import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad1d_kernel(
    X, OUT,
    R, C,            # original x shape (R, C), contiguous
    PAD_L, PAD_R,
    PAD_VAL,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # out has shape (C, R + PAD_L + PAD_R)
    # out[m, n] = x[n - PAD_L, m] for PAD_L <= n < PAD_L + R, else PAD_VAL
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None]   # (BM,1) out row = orig col m
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, :]   # (1,BN) out col (padded)

    src_n = offs_n - PAD_L                              # (1,BN) orig row index
    valid = (src_n >= 0) & (src_n < R) & (offs_m >= 0) & (offs_m < C)

    # x is (R, C) contiguous; x[src_n, offs_m] -> (BM,BN)
    x_ptrs = X + src_n * C + offs_m
    val = tl.load(x_ptrs, mask=valid, other=PAD_VAL)

    out_w = R + PAD_L + PAD_R
    out_ptrs = OUT + offs_m * out_w + offs_n
    tl.store(out_ptrs, val, mask=(offs_m >= 0) & (offs_m < C) & (offs_n >= 0) & (offs_n < out_w))


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        pad_l, pad_r = self.pad_size
        out_w = R + pad_l + pad_r
        out = torch.empty((C, out_w), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(C, BLOCK_M), triton.cdiv(out_w, BLOCK_N))
        _transpose_pad1d_kernel[grid](
            x, out,
            R, C,
            pad_l, pad_r,
            self.pad_value,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
