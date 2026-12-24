import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr,          # *fp32  (B, C, H, W)
    other_ptr,      # *fp32  (B, C, H, W)
    weight_ptr,     # *fp32  (C,)
    bias_ptr,       # *fp32  (C,)
    running_mean_ptr,   # *fp32 (C,)
    running_var_ptr,    # *fp32 (C,)
    out_ptr,        # *fp32  (B, C, H, W)
    C, H, W, HW,
    eps,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    total = HW
    start = tl.program_id(0) * BLOCK_SIZE
    for base in range(start, total, NUM_PROGS * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW

        c = offs // HW
        x = tl.load(x_ptr + offs, mask=mask)

        w = tl.load(weight_ptr + c, mask=mask)
        b = tl.load(bias_ptr + c, mask=mask)
        rm = tl.load(running_mean_ptr + c, mask=mask)
        rv = tl.load(running_var_ptr + c, mask=mask)

        denom = tl.sqrt(rv + eps)
        y = (x - rm) / denom * w + b

        xi = y.to(tl.int32)
        oi = tl.load(other_ptr + offs, mask=mask).to(tl.int32)
        xo = (xi ^ oi).to(tl.float32)

        tl.store(out_ptr + offs, xo, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.eps = float(self.batch_norm.eps)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        total = B * C * HW

        out = torch.empty_like(x)

        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        other = self.other

        BLOCK_SIZE = 1024
        NUM_PROGS = 256
        _bn2d_xor_kernel[(NUM_PROGS,)](
            x, other, weight, bias, running_mean, running_var, out,
            C, H, W, HW, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_PROGS=NUM_PROGS,
        )
        return out
