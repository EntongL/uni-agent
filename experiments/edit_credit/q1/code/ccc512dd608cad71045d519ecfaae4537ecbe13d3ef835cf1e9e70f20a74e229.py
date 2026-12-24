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
    momentum,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    # Reproduce nn.BatchNorm2d in *training* mode.  For each channel c the batch
    # statistics are the mean and the unbiased (N-1) variance over the B*HW
    # spatial samples.  Each program owns a disjoint slice of the flattened
    # (B*C*HW) buffer; the per-channel totals for that slice are reduced across
    # programs with atomics (the running buffers are never raced because every
    # program stores the same deterministic value).  y is then normalised with
    # those batch statistics and the integer truncation + bitwise_xor with
    # `other` is done in the same pass.
    HWc = HW * C
    total = HWc * C
    N = HWc
    start = tl.program_id(0) * BLOCK_SIZE

    sum_x = tl.zeros((BLOCK_SIZE,), tl.float32)
    sum_x2 = tl.zeros((BLOCK_SIZE,), tl.float32)
    cnt = tl.zeros((BLOCK_SIZE,), tl.float32)

    for base in range(start, total, NUM_PROGS * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        c = (offs // HWc) % C
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        sum_x += tl.where(mask, x, 0.0)
        sum_x2 += tl.where(mask, x * x, 0.0)
        cnt += tl.where(mask, 1.0, 0.0)

    # Per-channel totals across all programs for this program's channel slice.
    s1 = tl.atomic_add(running_mean_ptr + c, sum_x)
    s2 = tl.atomic_add(running_var_ptr + c, sum_x2)
    n = tl.atomic_add(other_ptr + c, cnt)

    mean = s1 / n
    # Unbiased variance via the numerically exact E2 formula:
    #   E2 = (sum_x2 - (sum_x)^2 / n) / (n - 1)
    var = (s2 - s1 * s1 / n) / (n - 1.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # Momentum-update the running buffers (training-mode side effect).
    rm = tl.load(running_mean_ptr + c, mask=c < C)
    rv = tl.load(running_var_ptr + c, mask=c < C)
    tl.store(running_mean_ptr + c, (1.0 - momentum) * rm + momentum * mean, mask=c < C)
    tl.store(running_var_ptr + c, (1.0 - momentum) * rv + momentum * var, mask=c < C)

    for base in range(start, total, NUM_PROGS * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        c = (offs // HWc) % C
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

        w = tl.load(weight_ptr + c, mask=mask)
        b = tl.load(bias_ptr + c, mask=mask)

        y = (x - mean) * rstd * w + b

        # int32 conversion in torch truncates toward zero; reproduce it.
        yi = tl.where(y >= 0, y.to(tl.int32), (y - 1).to(tl.int32))
        oi = tl.load(other_ptr + offs, mask=mask).to(tl.int32)
        xo = (yi ^ oi).to(tl.float32)

        tl.store(out_ptr + offs, xo, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.eps = float(self.batch_norm.eps)
        self.momentum = float(self.batch_norm.momentum)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W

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
            C, H, W, HW, self.eps, self.momentum,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_PROGS=NUM_PROGS,
        )
        return out
