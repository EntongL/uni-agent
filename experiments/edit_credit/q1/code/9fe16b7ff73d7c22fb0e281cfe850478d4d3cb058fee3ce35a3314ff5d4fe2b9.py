import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(x_ptr, out_ptr, C, D, H, W, eps, BLOCK: tl.constexpr):
    # grid: (B * C,)
    pid = tl.program_id(0)
    c = pid % C
    # spatial size for this channel
    n = D * H * W
    base = x_ptr + pid * n
    # compute mean and var over the whole spatial volume
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = tl.sum(total) / n
    var = tl.sum(total_sq) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        tl.store(out_ptr + pid * n + idx, norm, mask=mask)


@triton.jit
def _instance_norm_2d_kernel(x_ptr, out_ptr, C, H, W, eps, BLOCK: tl.constexpr):
    # grid: (B * C,)
    pid = tl.program_id(0)
    n = H * W
    base = x_ptr + pid * n
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = tl.sum(total) / n
    var = tl.sum(total_sq) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        tl.store(out_ptr + pid * n + idx, norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels_3d, in_channels_2d):
        super().__init__()
        self.eps = 1e-5

    def forward(self, x_3d, x_2d):
        out_3d = torch.empty_like(x_3d)
        out_2d = torch.empty_like(x_2d)

        B3, C3, D, H, W = x_3d.shape
        B2, C2, H2, W2 = x_2d.shape

        _instance_norm_3d_kernel[(B3 * C3,)](
            x_3d, out_3d, C3, D, H, W, self.eps, BLOCK=1024,
        )
        _instance_norm_2d_kernel[(B2 * C2,)](
            x_2d, out_2d, C2, H2, W2, self.eps, BLOCK=1024,
        )
        return out_3d, out_2d
