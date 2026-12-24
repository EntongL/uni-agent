import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instnorm1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, L, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per channel
    base = x_ptr + pid * L
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L

    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd

    w = tl.load(w_ptr + pid).to(tl.float32)
    b = tl.load(b_ptr + pid).to(tl.float32)
    y = y * w + b

    out = out_ptr + pid * L
    tl.store(out + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.instance_norm = nn.InstanceNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine
        )

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            C, L = x.shape
            x3 = x.unsqueeze(0)
        else:
            x3 = x
            B, C, L = x3.shape

        out = torch.empty_like(x3)
        eps = self.instance_norm.eps
        weight = self.instance_norm.weight
        bias = self.instance_norm.bias

        BLOCK_SIZE = triton.next_power_of_2(L)
        _instnorm1d_kernel[(C,)](
            x3, weight, bias, out,
            C, L, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if x.dim() == 2:
            return out.squeeze(0)
        return out
