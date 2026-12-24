import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad1d_kernel(
    X, OUT,
    M, N,
    PAD_L, PAD_R,
    PAD_VAL,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # output row index in padded tensor
    out_row = offs_m
    # source row in transposed tensor (which is x[:, m])
    src_row = out_row - PAD_L
    # source col in x (which is x[n, m])
    src_col = offs_n

    valid = (src_row >= 0) & (src_row < M) & (src_col >= 0) & (src_col < N)

    # X is contiguous transposed tensor (M, N); element X[src_row, src_col]
    x_ptrs = X + src_row * N + src_col
    val = tl.load(x_ptrs, mask=valid, other=0.0)

    out_ptrs = OUT + out_row * (N + PAD_L + PAD_R) + src_col
    tl.store(out_ptrs, val, mask=(out_row >= 0) & (out_row < M + PAD_L + PAD_R))


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2).contiguous()
        M, N = x.shape
        pad_l, pad_r = self.pad_size
        out_w = N + pad_l + pad_r
        out = torch.empty((M, out_w), dtype=x.dtype, device=x.device)
        out.fill_(self.pad_value)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _transpose_pad1d_kernel[grid](
            x, out,
            M, N,
            pad_l, pad_r,
            self.pad_value,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
