import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_2d_kernel(X, OUT, M, HW, NIN: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # X and OUT viewed as 2D: (M, HW) where HW = H*W.
    # flip along dim0: out[i, hw] = sigmoid(x[M-1-i, hw])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * NIN + tl.arange(0, NIN)

    mask_m = offs_m < M
    mask_n = offs_n < HW
    mask = mask_m[:, None] & mask_n[None, :]

    src_m = (M - 1) - offs_m
    src_ptrs = X + src_m[:, None] * HW + offs_n[None, :]
    val = tl.load(src_ptrs, mask=mask)
    y = tl.sigmoid(val)
    dst_ptrs = OUT + offs_m[:, None] * HW + offs_n[None, :]
    tl.store(dst_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        x2 = x.reshape(M, HW)
        out2 = out.reshape(M, HW)

        NIN = 32
        BLOCK_SIZE = 16
        grid_m = triton.cdiv(M, BLOCK_SIZE)
        grid_n = triton.cdiv(HW, NIN)
        _flip_sigmoid_2d_kernel[(grid_m, grid_n)](x2, out2, M, HW, NIN=NIN, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(16, 32, 32)]


def get_init_inputs():
    return []
