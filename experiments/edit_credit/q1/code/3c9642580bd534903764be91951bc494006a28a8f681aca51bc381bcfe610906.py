import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    rm_ptr, rv_ptr,
    C, HW, eps, momentum,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per (n, c) instance
    c = pid % C
    n = pid // C

    base = x_ptr + (n * C + c) * HW
    offs = tl.arange(0, BLK)

    # ---- load the whole instance once (single vectorized read) ----
    mask = offs < HW
    v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # ---- in-register reduction: mean + biased variance ----
    mean = tl.sum(v) / HW
    d = v - mean
    var = tl.sum(d * d) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- running stats (in-place) ----
    rm = tl.load(rm_ptr + c)
    rv = tl.load(rv_ptr + c)
    tl.store(rm_ptr + c, (1.0 - momentum) * rm + momentum * mean)
    tl.store(rv_ptr + c, (1.0 - momentum) * rv + momentum * var)

    # ---- affine normalize from the register buffer, single store ----
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    y = d * (w * rstd) + b
    tl.store(out_ptr + (n * C + c) * HW + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N * C,)
        _instance_norm_kernel[grid](
            x, self.weight, self.bias, out,
            self.running_mean, self.running_var,
            C, H * W, self.eps, self.momentum,
            BLK=1024,
        )
        return out
