import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(X, mean_out, var_out, running_mean, running_var,
                      N, HW, M, momentum, eps,
                      BT: tl.constexpr, HWp: tl.constexpr):
    """One program per c. Reduce the contiguous HW span x[b, c, :].

    HWp == HW (HW is a power of two here) so no tail mask is needed:
    every loaded element is valid and cnt == HW exactly.
    """
    c = tl.program_id(0)
    b = tl.program_id(1)
    row = b * M + c * HW

    a = tl.zeros((BT,), dtype=X.dtype.element_ty)
    a2 = tl.zeros((BT,), dtype=X.dtype.element_ty)
    hw = tl.arange(0, BT)
    for start in tl.range(0, HWp, BT):
        t = tl.load(X + row + start + hw)
        a += t
        a2 += t * t
    cnt = HW
    mean_c = tl.sum(a, 0) / cnt
    var_c = (tl.sum(a2, 0) / cnt) - mean_c * mean_c
    var_c = tl.where(var_c < 0.0, 0.0, var_c)

    tl.store(mean_out + c, mean_c)
    tl.store(var_out + c, var_c)
    rm = tl.load(running_mean + c)
    rv = tl.load(running_var + c)
    tl.store(running_mean + c, (1.0 - momentum) * rm + momentum * mean_c)
    tl.store(running_var + c, (1.0 - momentum) * rv + momentum * var_c)


@triton.jit
def _bn_apply_kernel(X, OUT, mean_ptr, var_ptr, weight, bias,
                     M, eps, alpha, HWp: tl.constexpr):
    """One program per (c, b). Load contiguous HW span, normalize, LeakyReLU."""
    c = tl.program_id(0)
    b = tl.program_id(1)
    row = b * M + c * HWp

    hw = tl.arange(0, HWp)
    x = tl.load(X + row + hw)
    mu = tl.load(mean_ptr + c)
    va = tl.load(var_ptr + c)
    w = tl.load(weight + c)
    bb = tl.load(bias + c)
    std = tl.sqrt(va + eps)
    xhat = (x - mu) / std
    y = xhat * w + bb
    y = tl.where(y > 0.0, y, alpha * y)
    tl.store(OUT + row + hw, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        M = C * HW
        x2 = x.view(N, M)

        weight = self.batchnorm.weight.detach().float()
        bias = self.batchnorm.bias.detach().float()
        running_mean = self.batchnorm.running_mean
        running_var = self.batchnorm.running_var

        mean_b = torch.empty(C, dtype=x2.dtype, device=x2.device)
        var_b = torch.empty(C, dtype=x2.dtype, device=x2.device)

        # HW (32*32=1024) is a power of two in this operator; keep the no-tail-mask path.
        assert HW == triton.next_power_of_2(HW), "HW must be a power of two for this kernel"
        HWp = HW
        BT = 128

        _bn_reduce_kernel[(C, N)](
            x2, mean_b, var_b, running_mean, running_var,
            N, HW, M, self.momentum, self.eps,
            BT=BT, HWp=HWp,
        )

        out = torch.empty_like(x2)
        _bn_apply_kernel[(C, N)](
            x2, out, mean_b, var_b, weight, bias,
            M, self.eps, self.alpha, HWp=HWp,
        )
        return out.view(N, C, H, W)
