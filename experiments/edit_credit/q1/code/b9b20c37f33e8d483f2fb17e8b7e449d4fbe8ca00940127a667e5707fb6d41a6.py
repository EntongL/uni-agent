import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_partial_kernel(
    x_ptr, partial_sum_ptr, partial_sq_ptr,
    C, D, H, W,
    BLOCK: tl.constexpr,
):
    # Each program handles one (c, n) slice; computes sum and sum-of-squares
    # over the spatial dims for that (c, n).
    c = tl.program_id(0)
    n = tl.program_id(1)

    spatial = D * H * W
    base = (n * C + c) * spatial

    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals

    tl.store(partial_sum_ptr + c * tl.num_programs(1) + n, tl.sum(total))
    tl.store(partial_sq_ptr + c * tl.num_programs(1) + n, tl.sum(total_sq))


@triton.jit
def _bn3d_apply_kernel(
    x_ptr, weight_ptr, bias_ptr, partial_sum_ptr, partial_sq_ptr,
    out_ptr,
    N, C, D, H, W,
    eps,
    hardtanh_min, hardtanh_max,
    BLOCK: tl.constexpr,
):
    # Each program handles one (c, n) slice for the normalize/store pass.
    # It first combines the N channel partials to obtain the channel mean/var.
    c = tl.program_id(0)
    n = tl.program_id(1)

    spatial = D * H * W
    total_elems = N * spatial

    psum = tl.zeros((BLOCK,), dtype=tl.float32)
    psq = tl.zeros((BLOCK,), dtype=tl.float32)
    for nn in range(0, N):
        psum += tl.load(partial_sum_ptr + c * N + nn)
        psq += tl.load(partial_sq_ptr + c * N + nn)

    count = tl.cast(total_elems, tl.float32)
    mean = tl.sum(psum) / count
    var = tl.sum(psq) / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    base = (n * C + c) * spatial
    for off in range(0, spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(y, hardtanh_min), hardtanh_max)
        tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, hardtanh_min, hardtanh_max):
        super().__init__()
        self.batch_norm3d = nn.BatchNorm3d(num_features, eps=eps, momentum=momentum)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        self.eps = eps
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        x = x.contiguous()
        N, C, D, H, W = x.shape
        out = torch.empty_like(x)
        dev = x.device
        partial_sum = torch.empty((C, N), device=dev, dtype=torch.float32)
        partial_sq = torch.empty((C, N), device=dev, dtype=torch.float32)

        _bn3d_partial_kernel[(C, N)](
            x, partial_sum, partial_sq,
            C, D, H, W,
            BLOCK=1024,
        )
        _bn3d_apply_kernel[(C, N)](
            x,
            self.batch_norm3d.weight,
            self.batch_norm3d.bias,
            partial_sum, partial_sq,
            out,
            N, C, D, H, W,
            self.eps,
            self.hardtanh_min,
            self.hardtanh_max,
            BLOCK=1024,
        )
        return out
