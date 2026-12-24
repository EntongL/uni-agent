import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(
    X,          # (B, C, H, W) contiguous
    Pooled,     # (B, C) intermediate channel means
    Out,        # (B, C, 1, 1)
    B, C,
    HW,         # spatial length, runtime
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    HWi = HW

    # per-channel spatial sum
    acc = tl.zeros((BLOCK_H,), dtype=X.dtype.element_ty)
    base = X + pid * HWi
    for start in tl.range(0, HWi, BLOCK_H):
        offs_h = start + tl.arange(0, BLOCK_H)
        mask_h = offs_h < HWi
        x = tl.load(base + offs_h, mask=mask_h, other=0.0)
        acc += x

    mean = tl.sum(acc, axis=0) / (HWi * 1.0)
    tl.store(Pooled + pid, mean)


@triton.jit
def _matmul_row_kernel(
    Pooled,     # (B, C)
    Out,        # (B, C, 1, 1)
    C,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    base = Pooled + pid * C
    p = tl.load(base + offs_c, mask=mask_c, other=0.0)
    ssq = tl.sum(p * p, axis=0)
    tl.store(Out + pid * C + offs_c, ssq, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device
        pooled = torch.empty((B, C), device=dev, dtype=x.dtype)
        out = torch.empty((B, C, 1, 1), device=dev, dtype=x.dtype)
        BLOCK_H = 1024
        BLOCK_C = triton.next_power_of_2(max(1, C))
        _avgpool_matmul_kernel[(B * C,)](
            x, pooled, out, B, C, HW, BLOCK_H=BLOCK_H
        )
        _matmul_row_kernel[(B,)](
            pooled, out, C, BLOCK_C=BLOCK_C
        )
        return out
