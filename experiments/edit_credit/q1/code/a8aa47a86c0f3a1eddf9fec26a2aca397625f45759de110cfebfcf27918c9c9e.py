import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_1d_kernel(
    x_ptr,          # input, shape (C, L), contiguous
    weight_ptr,     # affine weight, shape (C,)
    bias_ptr,       # affine bias, shape (C,)
    out_ptr,        # output, shape (C, L), contiguous
    L,              # sequence length (number of elements per channel)
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    base = x_ptr + c * L
    wbase = weight_ptr + c
    bbase = bias_ptr + c
    obase = out_ptr + c * L

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L

    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    y = y.to(x_ptr.dtype.element_ty)

    w = tl.load(wbase)
    b = tl.load(bbase)
    out = y.to(x_ptr.dtype.element_ty) * w + b

    tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        # x shape: (C, L) for 2D input to InstanceNorm1d
        C, L = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)

        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(C, device=x.device, dtype=x.dtype)
            bias = torch.zeros(C, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(L)
        _instance_norm_1d_kernel[(C,)](
            x, weight, bias, out,
            L, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
