import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    x_ptr, mean_ptr, var_ptr,
    C, HW,
    BLOCK_HW: tl.constexpr,
):
    # One program per (n, c): reduce the channel plane to (mean, var) and
    # accumulate into the batch-wide mean/var accumulators.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (n * C + c) * HW
    s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    sq = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        s += tl.sum(x)
        sq += tl.sum(x * x)
    # Accumulate batch-wide sum / sum-of-squares (mean/var are the same layout).
    tl.atomic_add(mean_ptr + c, tl.sum(s))
    tl.atomic_add(var_ptr + c, tl.sum(sq))


@triton.jit
def _bn_normalize_kernel(
    x_ptr, out_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr,
    C, Ctot, HW, B, eps,
    BLOCK_HW: tl.constexpr,
):
    # One program per (n, c): normalize channel c of x and write it into the
    # concatenated output at channel offset c_off (out has Ctot channels).
    n = tl.program_id(0)
    c = tl.program_id(1)
    c_off = tl.program_id(2)
    c_in = c_off + c
    sum_all = tl.load(mean_ptr + c_in)
    sumsq_all = tl.load(var_ptr + c_in)
    mean = sum_all / (B * HW)
    var = sumsq_all / (B * HW) - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    weight = tl.load(weight_ptr + c_in)
    bias = tl.load(bias_ptr + c_in)
    base = x_ptr + (n * C + c) * HW
    obase = out_ptr + (n * Ctot + c_in) * HW
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        y = (x - mean) * rstd * weight + bias
        tl.store(obase + h_off, y, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        Ctot = C1 + C2
        HW = H * W

        out = torch.empty((B, Ctot, H, W), dtype=x1.dtype, device=x1.device)

        # Batch-wide sum / sum-of-squares accumulators (mean/var buffers).
        sum1 = torch.zeros(C1, dtype=x1.dtype, device=x1.device)
        sumsq1 = torch.zeros(C1, dtype=x1.dtype, device=x1.device)
        sum2 = torch.zeros(C2, dtype=x1.dtype, device=x1.device)
        sumsq2 = torch.zeros(C2, dtype=x1.dtype, device=x1.device)

        BLOCK_HW = 256

        _bn_reduce_kernel[(B, C1)](
            x1, sum1, sumsq1, C1, HW, BLOCK_HW=BLOCK_HW,
        )
        _bn_reduce_kernel[(B, C2)](
            x2, sum2, sumsq2, C2, HW, BLOCK_HW=BLOCK_HW,
        )

        _bn_normalize_kernel[(B, C1, 1)](
            x1, out, sum1, sumsq1, self.bn1.weight, self.bn1.bias,
            C1, Ctot, HW, B, self.bn1.eps, BLOCK_HW=BLOCK_HW,
        )
        _bn_normalize_kernel[(B, C2, 1)](
            x2, out[:, C1:], sum2, sumsq2, self.bn2.weight, self.bn2.bias,
            C2, Ctot, HW, B, self.bn2.eps, BLOCK_HW=BLOCK_HW,
        )

        return out
