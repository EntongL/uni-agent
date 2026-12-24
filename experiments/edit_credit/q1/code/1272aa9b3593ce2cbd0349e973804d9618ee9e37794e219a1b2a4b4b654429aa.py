import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr,
    out_ptr,
    N, C, D, H, W,
    eps,
    hardtanh_min, hardtanh_max,
    BLOCK: tl.constexpr,
):
    # BatchNorm3d: for each channel c, normalize over (N, D, H, W).
    c = tl.program_id(0)

    spatial = D * H * W
    total_elems = N * spatial

    # First pass: compute sum and sum-of-squares over all (n, spatial) for channel c.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, total_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        # channel c element at linear index idx: n = idx // spatial, s = idx % spatial
        n = idx // spatial
        s = idx - n * spatial
        addr = (n * C + c) * spatial + s
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals

    count = tl.cast(total_elems, tl.float32)
    mean = tl.sum(total) / count
    var = tl.sum(total_sq) / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    # Second pass: normalize and apply hardtanh.
    for off in range(0, total_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        n = idx // spatial
        s = idx - n * spatial
        addr = (n * C + c) * spatial + s
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(y, hardtanh_min), hardtanh_max)
        tl.store(out_ptr + addr, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        grid = (C,)
        _bn3d_hardtanh_kernel[grid](
            x,
            self.batch_norm3d.weight,
            self.batch_norm3d.bias,
            out,
            N, C, D, H, W,
            self.eps,
            self.hardtanh_min,
            self.hardtanh_max,
            BLOCK=1024,
        )
        return out
