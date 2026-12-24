import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_fwd_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, running_mean_ptr, running_var_ptr,
    eps, momentum, alpha, N, H, W,
    BLK_N, BLK_H, BLK_W,
):
    c = tl.program_id(0)
    HW01 = H * W
    BN = tl.constexpr(BLK_N)
    BH = tl.constexpr(BLK_H)
    BW = tl.constexpr(BLK_W)

    offs_n = tl.arange(0, BN)
    offs_h = tl.arange(0, BH)
    offs_w = tl.arange(0, BW)

    elem = (
        offs_n[:, None, None].to(tl.int64) * H * W
        + offs_h[None, :, None].to(tl.int64) * W
        + offs_w[None, None, :]
    )
    off = (c * HW01).to(tl.int64) + elem

    x = tl.load(x_ptr + off)
    x2 = x * x

    sum_x = tl.sum(x, 0) + tl.sum(x, 1) + tl.sum(x, 2)
    sum_x2 = tl.sum(x2, 0) + tl.sum(x2, 1) + tl.sum(x2, 2)

    total = N * HW01
    mean = sum_x / total
    inv = 1.0 / total
    var = (sum_x2 * inv) - mean * mean
    rstd = tl.rsqrt(var + eps)

    gamma = tl.load(w_ptr + c)
    beta = tl.load(b_ptr + c)

    val = (x - mean) * rstd * gamma + beta
    val = tl.where(val > 0.0, val, alpha * val)

    tl.store(y_ptr + off, val)

    one_mom = 1.0 - momentum
    rm0 = tl.load(running_mean_ptr + c)
    rv0 = tl.load(running_var_ptr + c)
    tl.store(running_mean_ptr + c, one_mom * rm0 + momentum * mean)
    tl.store(running_var_ptr + c, one_mom * rv0 + momentum * var)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self._eps = float(eps)
        self._momentum = float(momentum)
        self._alpha = float(alpha)

    def forward(self, x):
        bn = self.batchnorm
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        if bn.affine:
            w = bn.weight
            b = bn.bias
        else:
            w = torch.ones(C, device=x.device, dtype=x.dtype)
            b = torch.zeros(C, device=x.device, dtype=x.dtype)
        if bn.running_mean is None:
            rm = torch.zeros(C, device=x.device, dtype=x.dtype)
            rv = torch.ones(C, device=x.device, dtype=x.dtype)
        else:
            rm = bn.running_mean
            rv = bn.running_var

        BLK_N = min(32, triton.next_power_of_2(max(1, N)))
        BLK_H = min(16, triton.next_power_of_2(max(1, H)))
        BLK_W = min(32, triton.next_power_of_2(max(1, W)))

        _bn2d_fwd_kernel[(C,)](
            x, out, w, b, rm, rv,
            self._eps, self._momentum, self._alpha, N, H, W,
            BLK_N, BLK_H, BLK_W,
        )
        return out


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
