import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    rm_ptr, rv_ptr,
    C, H, W, eps, momentum,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per (n, c) instance
    c = pid % C
    n = pid // C

    # base pointer of this instance: x[n, c, :, :]
    base = x_ptr + (n * C + c) * H * W

    # ---- pass 1: mean ----
    offs = tl.arange(0, BLK)
    s1 = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, H * W, BLK):
        mask = start + offs < H * W
        v = tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
        s1 += v
    mean = tl.sum(s1) / (H * W)

    # ---- pass 2: variance (biased) ----
    s2 = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, H * W, BLK):
        mask = start + offs < H * W
        v = tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
        d = v - mean
        s2 += d * d
    var = tl.sum(s2) / (H * W)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- running stats (in-place) ----
    rm = tl.load(rm_ptr + c)
    rv = tl.load(rv_ptr + c)
    rm_new = (1.0 - momentum) * rm + momentum * mean
    rv_new = (1.0 - momentum) * rv + momentum * var
    tl.store(rm_ptr + c, rm_new)
    tl.store(rv_ptr + c, rv_new)

    # ---- pass 3: affine normalize + store ----
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    obase = out_ptr + (n * C + c) * H * W
    for start in range(0, H * W, BLK):
        mask = start + offs < H * W
        v = tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(obase + start + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        BLK = 1024
        _instance_norm_kernel[grid](
            x, self.weight, self.bias, out,
            self.running_mean, self.running_var,
            C, H, W, self.eps, self.momentum,
            BLK=BLK,
        )
        return out
