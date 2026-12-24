import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(
    X,          # (B, C, H, W) contiguous
    Out,        # (B, C, 1, 1)
    B, C,
    HW,         # spatial length, runtime
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    HWi = HW
    acc = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    for start in tl.range(0, HWi, BLOCK_H):
        offs_h = start + tl.arange(0, BLOCK_H)
        mask_h = offs_h < HWi
        ptr = X + pid * C * HWi + offs_c[:, None] * HWi + offs_h[None, :]
        m = mask_c[:, None] & mask_h[None, :]
        x = tl.load(ptr, mask=m, other=0.0)
        acc += tl.sum(x, axis=1)

    mean = acc / (HWi * 1.0)          # (BLOCK_C,)
    ssq = tl.sum(mean * mean, axis=0)  # scalar

    out_off = pid * C + offs_c
    tl.store(Out + out_off, ssq, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_H = 1024
        _avgpool_matmul_kernel[(B,)](
            x, out, B, C, HW, BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C
        )
        return out
