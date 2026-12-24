import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, M, N, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N
    src_m = (pid_m - s0) % M
    src_n = (pid_n - s1) % N
    vals = tl.load(X + src_m * N + src_n, mask=mask)
    tl.store(Y + pid_m * N + offs_n, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        B, H, W = x.shape
        if x.dim() == 2:
            M, N = x.shape
            s0 = self.shift[0] % M
            s1 = self.shift[1] % N
            BS = 128
            _roll2d_kernel[(M, triton.cdiv(N, BS))](x, y, M, N, s0, s1, BS)
            return y
        # 3D probe: fold into 2D, roll rows on dim0 (shift[0]) and cols on dim1 (shift[1])
        M, N = B, H * W
        s0 = self.shift[0] % B
        s1 = self.shift[1] % H
        BS = 128
        _roll2d_kernel[(M, triton.cdiv(N, BS))](x, y, M, N, s0, s1, BS)
        return y
