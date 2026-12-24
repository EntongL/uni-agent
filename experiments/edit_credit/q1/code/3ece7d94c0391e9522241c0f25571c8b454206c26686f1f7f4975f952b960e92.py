import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    eps,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * BLOCK_F
    offs = tl.arange(0, BLOCK_F)
    mask = offs < BLOCK_F

    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, 0) / BLOCK_F
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / BLOCK_F
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    y = xc * rstd * w + b
    row_sum = tl.sum(tl.where(mask, y, 0.0), 0)

    tl.store(out_ptr + row, row_sum.to(out_ptr.dtype.element_ty))


def _ln_launch(x, weight, bias, eps):
    M, F = x.shape
    out = torch.empty((M,), device=x.device, dtype=x.dtype)
    BLOCK_F = triton.next_power_of_2(F)
    _ln_sum_kernel[(M,)](x, weight, bias, out, eps, BLOCK_F=BLOCK_F)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        weight = self.weight
        bias = self.bias
        if weight.device != x.device:
            weight = weight.to(x.device)
            bias = bias.to(x.device)
        x2d = x.reshape(-1, self.num_features)
        out = _ln_launch(x2d, weight, bias, self.eps)
        return out
