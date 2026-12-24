import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    w1, b1, w2, b2,
    N, C1, C2, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    if c < C1:
        C = C1
        x_ptr = x1_ptr
        w = tl.load(w1 + c)
        b = tl.load(b1 + c)
    else:
        C = C2
        x_ptr = x2_ptr
        w = tl.load(w2 + (c - C1))
        b = tl.load(b2 + (c - C1))
    # pass 1: per-channel stats over (N, HW)
    total = 0.0
    total_sq = 0.0
    for n in range(0, N):
        base = n * C * HW + (c if c < C1 else (c - C1)) * HW
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
    numel = N * HW
    mean = total / numel
    var = total_sq / numel - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    scale = w * rstd
    shift = b - mean * scale
    # pass 2: normalize and write to concatenated output
    out_c = c
    for n in range(0, N):
        in_base = n * C * HW + (c if c < C1 else (c - C1)) * HW
        out_base = (n * (C1 + C2) + out_c) * HW
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            v = tl.load(x_ptr + in_base + idx, mask=mask, other=0.0)
            y = v * scale + shift
            tl.store(out_ptr + out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=dev)
        _bn_cat_kernel[(C1 + C2,)](
            x1, x2, out,
            self.w1, self.b1, self.w2, self.b2,
            N, C1, C2, HW, self.eps,
            BLOCK=1024,
        )
        return out
