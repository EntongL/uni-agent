import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(
    X,          # (B, C, H, W) contiguous
    Out,        # (B, C, 1, 1)
    HW,         # spatial length, runtime
    BLOCK_H: tl.constexpr,
):
    # one program per (b, c) -> pid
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
    # matmul of (B,C,1,1)@(B,C,1,1): out[b,c,0,0] = pooled[b,c]^2
    tl.store(Out + pid, mean * mean)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_H = 1024
        _avgpool_matmul_kernel[(B * C,)](
            x, out, HW, BLOCK_H=BLOCK_H
        )
        return out
