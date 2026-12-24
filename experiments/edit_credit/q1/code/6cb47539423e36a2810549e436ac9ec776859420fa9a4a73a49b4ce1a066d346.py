import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
import triton
import triton.language as tl


@triton.jit
def _bn2d_fwd_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr, running_mean_ptr, running_var_ptr,
    num_batches, eps, momentum, alpha, N, HW, C,
    BLK_N, BLK_H, BLK_W,
):
    c = tl.program_id(0)

    offs_n = tl.arange(0, BLK_N)
    offs_h = tl.arange(0, BLK_H)
    offs_w = tl.arange(0, BLK_W)
    hmask = offs_h < HW[0]
    wmask = offs_w < HW[1]

    # 3D element index: n*HW[0]*HW[1] + h*HW[1] + w
    elem = (
        offs_n[:, None, None].to(tl.int64) * HW[0] * HW[1]
        + offs_h[None, :, None].to(tl.int64) * HW[1]
        + offs_w[None, None, :]
    )
    xptr = x_ptr + (c * HW[0] * HW[1] + elem).to(tl.int64)

    x = tl.load(xptr)
    x2 = x * x

    sum_x = tl.sum(x, 0) + tl.sum(x, 1) + tl.sum(x, 2)
    sum_x2 = tl.sum(x2, 0) + tl.sum(x2, 1) + tl.sum(x2, 2)

    total = N * HW[0] * HW[1]
    mean = sum_x / total
    inv = 1.0 / total
    mean2 = sum_x2 * inv
    var = mean2 - mean * mean
    rstd = tl.rsqrt(var + eps)

    gamma = tl.load(w_ptr + c)
    beta = tl.load(b_ptr + c)

    y = (x - mean) * rstd * gamma + beta
    y = tl.where(y > 0.0, y, alpha * y)

    tl.store(out_ptr + (c * HW[0] * HW[1] + elem).to(tl.int64), y)

    one_mom = 1.0 - momentum
    new_mean = one_mom * mean + momentum * tl.load(running_mean_ptr + c)
    new_var = one_mom * var + momentum * tl.load(running_var_ptr + c)
    tl.store(running_mean_ptr + c, new_mean)
    tl.store(running_var_ptr + c, new_var)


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
        total = N * H * W

        if bn.affine:
            w = bn.weight
            b = bn.bias
        else:
            w = None
            b = None

        out = torch.empty_like(x)
        if w is None:
            dev = x.device
            w = torch.ones(C, device=dev, dtype=x.dtype)
            b = torch.zeros(C, device=dev, dtype=x.dtype)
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
            N, self._eps, self._momentum, self._alpha,
            N, (H, W), C,
            BLK_N, BLK_H, BLK_W,
        )
        return out


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
