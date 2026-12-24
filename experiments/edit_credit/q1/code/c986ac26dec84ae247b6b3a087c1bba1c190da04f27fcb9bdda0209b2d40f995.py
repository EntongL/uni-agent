import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _plane_mean(X, HW, C, n, c, BLOCK_P: tl.constexpr):
    # Mean over the (H,W) plane of channel c in sample n, via vector loads.
    xptr = X + (n * C + c) * HW
    p = tl.arange(0, BLOCK_P)
    s = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for start in range(0, HW, BLOCK_P):
        tile = tl.load(xptr + start + p, mask=(start + p) < HW, other=0.0).to(tl.float32)
        s += tile
    return tl.sum(s, axis=0) / HW


@triton.jit
def _avgpool_matmul_kernel(X, OUT, HW, C, OUT_STRIDE,
                           OH: tl.constexpr, OW: tl.constexpr, BLOCK_P: tl.constexpr):
    # One program per (n, c).  out[n, c, :, :] = mean(n, c) * mean(n, 0).
    # mean(n, c) is the adaptive-avg-pool value of channel c; mean(n, 0) is the
    # reference's channel-0 value (a scalar broadcast over the (OH, OW) output cell).
    # The product is computed in fp32 and cast to the output dtype to reduce rounding.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    mean_c = _plane_mean(X, HW, C, pid_n, pid_c, BLOCK_P)
    mean_0 = _plane_mean(X, HW, C, pid_n, 0, BLOCK_P)
    v = (mean_c * mean_0).to(OUT.dtype.element_ty)
    base = pid_n * OUT_STRIDE + pid_c * OW
    for oh in range(OH):
        for ow in range(OW):
            tl.store(OUT + base + oh * OW + ow, v)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.output_size
        HW = H * W
        # fp32 output to match the reference's float precision (avoids fp16 product
        # rounding).  Shape matches the reference exactly: (N, C, OH, OW).
        out = torch.empty((N, C, OH, OW), dtype=torch.float32, device=x.device)
        _avgpool_matmul_kernel[(N, C)](
            x, out, HW, C, C * OH * OW,
            OH=OH, OW=OW, BLOCK_P=64,
        )
        return out
