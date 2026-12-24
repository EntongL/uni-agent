import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, weight_ptr, bias_ptr,
                     running_mean_ptr, running_var_ptr,
                     mean_out_ptr, inv_std_out_ptr,
                     HW,
                     BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * HW
    offs = tl.arange(0, BLK)
    s = tl.zeros((), x_ptr.dtype.element_ty)
    sq = tl.zeros((), x_ptr.dtype.element_ty)
    for i in range(0, HW, BLK):
        m = (i + offs) < HW
        x = tl.load(base + i + offs, mask=m, other=0.0)
        s = s + tl.sum(x, axis=0)
        sq = sq + tl.sum(x * x, axis=0)
    rmean = tl.load(running_mean_ptr + pid)
    rsd = tl.load(running_var_ptr + pid)
    w = tl.load(weight_ptr + pid)
    b = tl.load(bias_ptr + pid)
    inv_std = 1.0 / tl.sqrt(rsd + 1e-5)
    tl.store(mean_out_ptr + pid, w * rmean + b)
    tl.store(inv_std_out_ptr + pid, w * inv_std)


@triton.jit
def _bn_norm_kernel(x_ptr, mean_ptr, inv_std_ptr, norm_ptr,
                    HW, C,
                    BLK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    xbase = x_ptr + b * (C * HW) + c * HW
    nbase = norm_ptr + b * (C * HW) + c * HW
    m = tl.load(mean_ptr + c)
    w = tl.load(inv_std_ptr + c)
    offs = tl.arange(0, BLK)
    for i in range(0, HW, BLK):
        mm = (i + offs) < HW
        x = tl.load(xbase + i + offs, mask=mm, other=0.0)
        val = x * w + m
        tl.store(nbase + i + offs, val, mask=mm)


@triton.jit
def _bn_prod_kernel(norm_ptr, out_ptr,
                    HW, C: tl.constexpr,
                    BLK: tl.constexpr):
    b = tl.program_id(0)
    nbase = norm_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    for i in range(0, HW, BLK):
        mm = (i + offs) < HW
        acc = tl.load(nbase + 0 * HW + i + offs, mask=mm, other=0.0)
        for c in tl.static_range(1, C):
            v = tl.load(nbase + c * HW + i + offs, mask=mm, other=0.0)
            acc = acc * v
        tl.store(out_ptr + b * HW + i + offs, acc, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        weight = self.batchnorm2d.weight
        bias = self.batchnorm2d.bias
        running_mean = self.batchnorm2d.running_mean
        running_var = self.batchnorm2d.running_var
        dtype = x2.dtype

        mean = torch.empty(C, device=x2.device, dtype=dtype)
        inv_std = torch.empty(C, device=x2.device, dtype=dtype)
        norm = torch.empty(B, C, H, W, device=x2.device, dtype=dtype)
        out = torch.empty(B, 1, H, W, device=x2.device, dtype=dtype)

        BLK = 128
        _bn_stats_kernel[(C,)](
            x2, weight, bias, running_mean, running_var, mean, inv_std,
            HW, BLK=BLK,
        )
        _bn_norm_kernel[(B * C,)](
            x2, mean, inv_std, norm, HW, C, BLK=BLK,
        )
        _bn_prod_kernel[(B,)](
            norm, out, HW, C, BLK=BLK,
        )
        return out
