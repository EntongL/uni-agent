import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, fill_value, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    ptr = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    y = tl.where(x == 0, fill_value, x)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        # reshape to 2D: (batch*in_channels, height*width)
        M = shape[0] * shape[1]
        N = shape[2] * shape[3]
        x2 = x.reshape(M, N)
        out2 = out.reshape(M, N)
        BLOCK_M = 32
        BLOCK_N = 128
        grid = (M // BLOCK_M, N // BLOCK_N)
        _masked_fill_kernel[grid](
            x2, out2, self.fill_value, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
