import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _meanvar_kernel(x_ptr, mean_ptr, var_ptr, N, HW, C, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    s = 0.0
    sq = 0.0
    for b in range(N):
        base = b * C * HW + c * HW
        for i in range(0, HW, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            v = tl.load(x_ptr + base + idx)
            s += tl.sum(v)
            sq += tl.sum(v * v)
    total = N * HW
    mean = s / total
    # unbiased variance: sum((x-mean)^2) / (N-1)
    # = (sum(x^2) - N*mean^2) / (N-1)
    # but we need sum((x-mean)^2) = sum(x^2) - 2*mean*sum(x) + N*mean^2 = sum(x^2) - N*mean^2
    var = (sq - total * mean * mean) / (total - 1)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)

@triton.jit
def _bn_prod_kernel(x_ptr, out_ptr, mean_ptr, var_ptr, w_ptr, bias_ptr, HW, eps, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    spid = tl.program_id(1)
    idx = spid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < HW
    c0 = tl.load(x_ptr + b * 3 * HW + idx, mask=mask, other=0)
    c1 = tl.load(x_ptr + b * 3 * HW + HW + idx, mask=mask, other=0)
    c2 = tl.load(x_ptr + b * 3 * HW + 2 * HW + idx, mask=mask, other=0)
    m0 = tl.load(mean_ptr + 0)
    v0 = tl.load(var_ptr + 0)
    m1 = tl.load(mean_ptr + 1)
    v1 = tl.load(var_ptr + 1)
    m2 = tl.load(mean_ptr + 2)
    v2 = tl.load(var_ptr + 2)
    w0 = tl.load(w_ptr + 0)
    b0 = tl.load(bias_ptr + 0)
    w1 = tl.load(w_ptr + 1)
    b1 = tl.load(bias_ptr + 1)
    w2 = tl.load(w_ptr + 2)
    b2 = tl.load(bias_ptr + 2)
    t0 = (c0 - m0) / tl.sqrt(v0 + eps) * w0 + b0
    t1 = (c1 - m1) / tl.sqrt(v1 + eps) * w1 + b1
    t2 = (c2 - m2) / tl.sqrt(v2 + eps) * w2 + b2
    result = t0 * t1 * t2
    tl.store(out_ptr + b * HW + idx, result, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        mean_buf = torch.empty(C, device=x.device, dtype=x.dtype)
        var_buf = torch.empty(C, device=x.device, dtype=x.dtype)
        _meanvar_kernel[(C,)](x, mean_buf, var_buf, B, HW, C, BLOCK=4096)
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLOCK2 = 1024
        grid = (B, triton.cdiv(HW, BLOCK2))
        _bn_prod_kernel[grid](x, out, mean_buf, var_buf, self.bn.weight, self.bn.bias, HW, self.eps, BLOCK2)
        return out
