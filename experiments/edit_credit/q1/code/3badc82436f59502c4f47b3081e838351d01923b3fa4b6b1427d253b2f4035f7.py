import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(
    X,          # (B, C, H, W) contiguous
    Out,        # (B, C, 1, 1)
    B, C, H, W,
    HW,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    x_base = X + pid * C * HW + offs_c * HW + tl.arange(0, HW)
    m = mask_c[:, None] & (tl.arange(0, HW)[None, :] < HW)
    x = tl.load(x_base, mask=m, other=0.0)

    mean = tl.sum(x, axis=1) / (HW * 1.0)          # (BLOCK_C,)
    ssq = tl.sum(mean * mean, axis=0)              # scalar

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
        _avgpool_matmul_kernel[(B,)](
            x, out, B, C, H, W, HW, BLOCK_C=BLOCK_C
        )
        return out
