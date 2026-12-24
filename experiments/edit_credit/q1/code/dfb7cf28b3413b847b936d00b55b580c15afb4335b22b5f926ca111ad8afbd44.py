import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, M, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_ptr = X + pid_m * M
    out_ptr = Out + pid_m * (M // 2)
    n_mask = offs_n < (M // 2)
    v0 = tl.load(x_ptr + 2 * offs_n, mask=n_mask, other=0.0)
    v1 = tl.load(x_ptr + 2 * offs_n + 1, mask=n_mask, other=0.0)
    a = tl.sigmoid(v0)
    b = tl.sigmoid(v1)
    a = a * tl.exp(v0) * a
    b = b * tl.exp(v1) * b
    y = (a + b) * 0.5
    tl.store(out_ptr + offs_n, y, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        out = torch.empty((B, M // 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(M // 2, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
