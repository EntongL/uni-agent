import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_stats_kernel(x_ptr, mean_ptr, rstd_ptr, n, eps, BLOCK: tl.constexpr):
    # grid: (n_slices,). Each program reduces one (batch, channel) slice.
    pid = tl.program_id(0)
    base = x_ptr + pid * n
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals
    mean = tl.sum(total) / n
    var = tl.sum(total_sq) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _norm_apply_kernel(x_ptr, out_ptr, mean_ptr, rstd_ptr, n, total, BLOCK: tl.constexpr):
    # grid: (cdiv(total, BLOCK),). Data-parallel over all elements.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    slice_id = offs // n
    mean = tl.load(mean_ptr + slice_id, mask=mask, other=0.0)
    rstd = tl.load(rstd_ptr + slice_id, mask=mask, other=0.0)
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    norm = (vals - mean) * rstd
    tl.store(out_ptr + offs, norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels_3d, in_channels_2d):
        super().__init__()
        self.eps = 1e-5

    def forward(self, x_3d, x_2d):
        x_3d = x_3d.contiguous()
        x_2d = x_2d.contiguous()
        B3, C3, D, H, W = x_3d.shape
        B2, C2, H2, W2 = x_2d.shape

        out_3d = torch.empty(x_3d.shape, dtype=x_3d.dtype, device=x_3d.device)
        out_2d = torch.empty(x_2d.shape, dtype=x_2d.dtype, device=x_2d.device)

        n3 = D * H * W
        n2 = H2 * W2
        total3 = B3 * C3 * n3
        total2 = B2 * C2 * n2

        mean3 = torch.empty(B3 * C3, dtype=torch.float32, device=x_3d.device)
        rstd3 = torch.empty(B3 * C3, dtype=torch.float32, device=x_3d.device)
        mean2 = torch.empty(B2 * C2, dtype=torch.float32, device=x_2d.device)
        rstd2 = torch.empty(B2 * C2, dtype=torch.float32, device=x_2d.device)

        _norm_stats_kernel[(B3 * C3,)](x_3d, mean3, rstd3, n3, self.eps, BLOCK=512)
        _norm_apply_kernel[(triton.cdiv(total3, 1024),)](
            x_3d, out_3d, mean3, rstd3, n3, total3, BLOCK=1024,
        )

        _norm_stats_kernel[(B2 * C2,)](x_2d, mean2, rstd2, n2, self.eps, BLOCK=256)
        _norm_apply_kernel[(triton.cdiv(total2, 1024),)](
            x_2d, out_2d, mean2, rstd2, n2, total2, BLOCK=1024,
        )

        return out_3d, out_2d
