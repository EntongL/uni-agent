import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(x_ptr, out_ptr, C, H, W, eps, num_ch,
                          BLOCK_HW: tl.constexpr):
    # Each program handles one (n, c) instance: normalize over H*W
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (n * C + c) * H * W
    # load all H*W values in tiles
    total = H * W
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)
    mean = acc_sum / total
    var = acc_sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd
        tl.store(out_ptr + (n * C + c) * H * W + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

    def forward(self, x):
        x = x.contiguous()
        n, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_HW = 1024
        grid = (n, C)
        _instance_norm_kernel[grid](
            x, out, C, H, W, self.eps, C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
