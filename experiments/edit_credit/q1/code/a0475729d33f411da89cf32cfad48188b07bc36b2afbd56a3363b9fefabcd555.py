import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool2d_kernel(x_ptr, y_ptr, B, C, H, W, inv_hw, BLOCK_HW: tl.constexpr):
    # out[b, c, 0, 0] = mean of x[b, c, :, :]
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * C + c) * H * W
    acc = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    for s in tl.range(0, H * W, BLOCK_HW):
        offs = s + tl.arange(0, BLOCK_HW)
        mask = offs < H * W
        v = tl.load(base + offs, mask=mask, other=0.0)
        acc += v
    out = tl.sum(acc) * inv_hw
    tl.store(y_ptr + b * C + c, out)


@triton.jit
def _matmul_kernel(y_ptr, out_ptr, B, C, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # y : (B, C, 1, 1).  out[b, c, 0, 0] = sum_m y[b, m, 0, 0] * y[b, c, 0, 0]
    b = tl.program_id(0)
    ci = tl.program_id(1)
    c0 = ci * BLOCK_N
    acc = tl.zeros((BLOCK_N,), dtype=y_ptr.dtype.element_ty)
    for k in tl.range(0, C, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        offs_c = c0 + tl.arange(0, BLOCK_N)
        a = tl.load(y_ptr + b * C + offs_k)
        bv = tl.load(y_ptr + b * C + offs_c)
        acc += a * bv
    tl.store(out_ptr + b * C + c0 + tl.arange(0, BLOCK_N), acc)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        B, C, H, W = x.shape
        y = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_HW = triton.next_power_of_2(H * W)
        _avgpool2d_kernel[(B, C)](x, y, B, C, H, W, 1.0 / (H * W), BLOCK_HW=BLOCK_HW)
        BN = 32
        BK = 32
        _matmul_kernel[(B, C // BN)](y, out, B, C, BLOCK_N=BN, BLOCK_K=BK)
        return out
