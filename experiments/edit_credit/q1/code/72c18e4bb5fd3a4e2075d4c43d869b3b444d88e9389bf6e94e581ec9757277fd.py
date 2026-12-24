import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, O, R,
                     C, H, W, HW,
                     sB, sC,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < H
    mask_n = offs_n < W
    mask = mask_m[:, None] & mask_n[None, :]
    base_b = pid_b * sB
    acc = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)
    for c in range(C):
        off = base_b + c * sC + offs_m[:, None] * W + offs_n[None, :]
        v = tl.load(X + off, mask=mask, other=1.0)
        acc = acc * v
    pi = acc.to(tl.int64)
    o = tl.load(O + offs_m[:, None] * W + offs_n[None, :], mask=mask, other=0)
    xi = o.to(tl.int64)
    res = pi ^ xi
    tl.store(R + pid_b * HW + offs_m[:, None] * W + offs_n[None, :], res.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (B, triton.cdiv(H, BLOCK_M), triton.cdiv(W, BLOCK_N))
        _prod_xor_kernel[grid](x, self.other, out, C, H, W, H * W,
                               C * H * W, H * W,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
