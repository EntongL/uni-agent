import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_eval_leaky_kernel(
    x_ptr, y_ptr, gamma_ptr, beta_ptr, rm_ptr, rv_ptr,
    eps, alpha, HW, N, H, W,
    BN: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    c = tl.program_id(0)

    on = tl.arange(0, BN)
    oh = tl.arange(0, BH)
    ow = tl.arange(0, BW)

    mask = (on[:, None, None] < N) & (oh[None, :, None] < H) & (ow[None, None, :] < W)

    off = c * HW + on[:, None, None] * HW + oh[None, :, None] * W + ow[None, None, :]

    x = tl.load(x_ptr + off, mask=mask)

    gamma = tl.load(gamma_ptr + c)
    beta = tl.load(beta_ptr + c)
    mean = tl.load(rm_ptr + c)
    var = tl.load(rv_ptr + c)
    rstd = tl.rsqrt(var + eps)

    val = (x - mean) * rstd * gamma + beta
    val = tl.where(val > 0.0, val, alpha * val)
    tl.store(y_ptr + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        bn = self.batchnorm
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        w = bn.weight if bn.affine else torch.ones(C, device=x.device, dtype=x.dtype)
        b = bn.bias if bn.affine else torch.zeros(C, device=x.device, dtype=x.dtype)
        rm = bn.running_mean if bn.running_mean is not None else torch.zeros(C, device=x.device, dtype=x.dtype)
        rv = bn.running_var if bn.running_var is not None else torch.ones(C, device=x.device, dtype=x.dtype)

        HW = H * W
        BN = int(triton.next_power_of_2(max(1, N)))
        BH = int(triton.next_power_of_2(max(1, H)))
        BW = int(triton.next_power_of_2(max(1, W)))

        _bn2d_eval_leaky_kernel[(C,)](
            x, out, w, b, rm, rv,
            float(bn.eps), float(self.leakyrelu.negative_slope), HW, N, H, W,
            BN, BH, BW,
        )
        return out


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
