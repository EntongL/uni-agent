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
    # Reproduce nn.BatchNorm2d in *training* mode, then the integer truncation
    # and bitwise_xor with `other`.  For each channel c the batch statistics are
    # the mean and the unbiased (N-1) variance over the B*HW spatial samples.
    #
    # Layout: flattened index f in [0, B*C*HW); channel c = (f // HW) % C.  A
    # program owns a contiguous strided slice (start, stride = NUM_PROGS*BLOCK)
    # that is exactly a union of whole channels, so its reduction accumulator is
    # constant across the whole slice.  Per-channel totals for that slice are
    # reduced across programs with atomics into a small (C,) buffer (the running
    # buffers are never raced because every program stores the same value).
    #
    # NOTE: loop bodies use distinct variable names so the Triton backend cannot
    # alias a loop-carried accumulator with a body-local vector.

    HWc = HW * C
    total = HWc * C
    start = tl.program_id(0) * BLOCK_SIZE
    stride = NUM_PROGS * BLOCK_SIZE

    # ---- accumulate per-channel sums over this program's channel slice ----
    acc1 = tl.zeros((BLOCK_SIZE,), tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), tl.float32)
    accn = tl.zeros((BLOCK_SIZE,), tl.float32)

    for base in range(start, total, stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        c = (offs // HWc) % C
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc1 += tl.where(mask, x, 0.0)
        acc2 += tl.where(mask, x * x, 0.0)
        accn += tl.where(mask, 1.0, 0.0)

    # ---- per-channel totals across all programs (deterministic values) ----
    tot1 = tl.atomic_add(running_mean_ptr + c, acc1)
    tot2 = tl.atomic_add(running_var_ptr + c, acc2)
    totn = tl.atomic_add(other_ptr + c, accn)

    mean = tot1 / totn
    # Unbiased variance via the numerically exact E2 formula:
    #   E2 = (sum_x2 - (sum_x)^2 / n) / (n - 1)
    var = (tot2 - tot1 * tot1 / totn) / (totn - 1.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- momentum-update the running buffers (training-mode side effect) ----
    rm = tl.load(running_mean_ptr + c, mask=c < C)
    rv = tl.load(running_var_ptr + c, mask=c < C)
    tl.store(running_mean_ptr + c, (1.0 - momentum) * rm + momentum * mean, mask=c < C)
    tl.store(running_var_ptr + c, (1.0 - momentum) * rv + momentum * var, mask=c < C)

    # ---- normalise, truncate toward zero, bitwise_xor ----
    for base in range(start, total, stride):
        offs2 = base + tl.arange(0, BLOCK_SIZE)
        mask2 = offs2 < total
        c2 = (offs2 // HWc) % C
        x2 = tl.load(x_ptr + offs2, mask=mask2, other=0.0)

        w = tl.load(weight_ptr + c2, mask=mask2)
        b = tl.load(bias_ptr + c2, mask=mask2)

        y = (x2 - mean) * rstd * w + b

        # int32 conversion in torch truncates toward zero; reproduce it.
        yi = tl.where(y >= 0, y.to(tl.int32), (y - 1).to(tl.int32))
        oi = tl.load(other_ptr + offs2, mask=mask2).to(tl.int32)
        xo = (yi ^ oi).to(tl.float32)

        tl.store(out_ptr + offs2, xo, mask=mask2)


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
