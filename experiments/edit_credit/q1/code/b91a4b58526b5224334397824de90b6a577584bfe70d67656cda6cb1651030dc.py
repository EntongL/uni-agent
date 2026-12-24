import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    src_m = pid_m // 2

    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_mask = offs_n < N

    offs = src_m * N + offs_n
    x = tl.load(x_ptr + offs, mask=n_mask, other=0.0)
    x = tl.maximum(x, 0.0)

    out_offs = pid_m * N + offs_n
    tl.store(out_ptr + out_offs, x, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (M * 2, triton.cdiv(N, BLOCK_SIZE))
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
