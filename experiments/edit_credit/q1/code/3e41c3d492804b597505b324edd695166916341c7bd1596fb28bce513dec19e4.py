import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_groupnorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n_groups, g_size, total, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid % n_groups
    base = g * g_size
    start = base
    end = base + g_size
    total_elems = end - start

    # ---- pass 1: mean of relu(x) over this group ----
    s = tl.zeros([BLOCK], dtype=tl.float32)
    n = 0
    for off in range(0, total_elems, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = idx < end
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        s += v
        n += tl.sum(mask.to(tl.float32))
    mean = tl.sum(s) / n

    # ---- pass 2: variance of relu(x) over this group ----
    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, total_elems, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = idx < end
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        d = v - mean
        ss += d * d
    var = tl.sum(ss) / n

    inv_std = 1.0 / tl.sqrt(var + eps)

    # ---- pass 3: normalize + affine, store ----
    for off in range(0, total_elems, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = idx < end
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        c = idx - base
        w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * inv_std * w + b
        tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        g_size = (C // self.num_groups) * H * W
        total = B * C * H * W
        out = torch.empty_like(x)
        grid = (B * self.num_groups,)
        _relu_groupnorm_kernel[grid](
            x, self.weight, self.bias, out,
            self.num_groups, g_size, total, self.eps,
            BLOCK=1024,
        )
        return out
