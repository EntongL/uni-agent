import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    N, C, HW, eps,
    TILE: tl.constexpr,
):
    # One program per channel c. Reduce over all N batch samples and HW spatial.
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
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_fused_kernel(
    x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, HW, eps,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(var + eps)
    offs = tl.arange(0, TILE)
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
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)

        tile = 1024
        _bn_stats_kernel[(C,)](x, mean, var, N, C, HW, eps, TILE=tile)
        _bn_fused_kernel[(C,)](x, mean, var, weight, bias, out, N, C, HW, eps, TILE=tile)
        return out
