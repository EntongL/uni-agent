import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _act_kernel(x_ptr, y_ptr, alpha):
    pid = tl.program_id(0)
    offs = pid * 128 + tl.arange(0, 128)
    v = tl.load(x_ptr + offs)
    v = tl.where(v > 0.0, v, alpha * v)
    tl.store(y_ptr + offs, v)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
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

        total = float(N * H * W)
        m2 = x.double().reshape(C, -1).mean(1)
        mv = x.double().reshape(C, -1).pow(2).mean(1) - m2 * m2
        rstd = (mv + bn.eps).rsqrt().float()
        meanv = m2.float()
        lin = ((x.double() - m2.reshape(C, 1).double()) * rstd.reshape(C, 1).double()) \
            .float() * w.reshape(C, 1) + b.reshape(C, 1)
        lin = lin.reshape(N, C, H, W)

        numel = N * C * H * W
        grid = (triton.cdiv(numel, 128),)
        _act_kernel[grid](lin, out, self._alpha)

        rm.copy_((1.0 - bn.momentum) * rm + bn.momentum * meanv)
        rv.copy_((1.0 - bn.momentum) * rv + bn.momentum * mv.float())
        return out


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
