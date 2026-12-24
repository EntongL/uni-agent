import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, HW, eps,
    TILE: tl.constexpr,
):
    # Single kernel, one program per channel c.
    # Phase 1: reduce mean/var over all N batch samples and HW spatial positions.
    # Phase 2: re-read and write out = y + y*y where y is the normalized value.
    c = tl.program_id(0)
    total = N * HW
    offs = tl.arange(0, TILE)

    s = tl.zeros((TILE,), dtype=tl.float32)
    ss = tl.zeros((TILE,), dtype=tl.float32)
    for n in range(0, N):
        base = (n * C + c) * HW
        for i in range(0, HW, TILE):
            idx = i + offs
            m = idx < HW
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
            s += v
            ss += v * v
    mean = tl.sum(s) / total
    var = tl.sum(ss) / total - mean * mean

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(var + eps)

    for n in range(0, N):
        base = (n * C + c) * HW
        for i in range(0, HW, TILE):
            idx = i + offs
            m = idx < HW
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
            y = (v - mean) * inv_std * w + b
            out = y + y * y
            tl.store(out_ptr + base + idx, out.to(x_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps

        bn = self.batch_norm
        if self.affine:
            weight = bn.weight
            bias = bn.bias
        else:
            weight = torch.ones(C, device=x.device, dtype=x.dtype)
            bias = torch.zeros(C, device=x.device, dtype=x.dtype)

        out = torch.empty_like(x)
        tile = 1024
        _bn_addcmul_kernel[(C,)](x, weight, bias, out, N, C, HW, eps, TILE=tile)
        return out
